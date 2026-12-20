# When Perfect Recall Lies

**How an Irrelevant Name Triggers a Knowledge Edit**

**Draft for author review · 19 December 2026 · No external submission**

[Read the paper](named.pdf) · [Anonymous ACL-style PDF](review.pdf) · [Anonymous ICML-style PDF](icml-review.pdf) · [Edit the text](paper.tex) · [LaTeX source archive](sources.zip) · [Inspect all 142 trials](../reports/answer-lab.html)

## Follow-up manuscripts

| Study | Named | Anonymous | Editable | Evidence |
| --- | --- | --- | --- | --- |
| Four Phrasings, One Effective Measurement | [PDF](signal-named.pdf) | [PDF](signal-review.pdf) | [LaTeX](signal-body.tex) · [Archive](signal-sources.zip) | [State estimation, bound and behavioral panel](../reports/12-signal.md) |
| What Remains After a Fact Is Removed? | [PDF](book-named.pdf) | [PDF](book-review.pdf) | [LaTeX](book-body.tex) · [Archive](book-sources.zip) | [Document, versions and withdrawal](../reports/13-book.md) |

The follow-ups have four pages of content or fewer, with references beginning on page four. [Reproduction and build instructions](../docs/followup-reproduction.md) cover both papers. The signal paper tests a measurement model. The document paper tests equivalence to refitting and preservation of specified responses. Each is a development study. The original paper below studies when to activate an edit.

These drafts share models, methods and project context. The document pilot reuses the first paper's analytic write and anchors. The signal paper reuses earlier development activations. Before publication, disclose related work and overlap, distinguish the shared methods from each new result and decide whether the document and gate studies make a stronger joint submission. None of the three has been submitted. The papers name Sepehr Laal and disclose Codex assistance. The author must review the evidence and text and confirm the byline and affiliation. The editing archives include author information.

## The result in a minute

We asked whether a small model could use answers supplied by a larger one. Directly transplanting a mapped hidden state reduced held-out accuracy. In a separate, deliberately favorable pilot, we gave the student ten teacher **text answers** and solved for a LoRA by regularized least squares. No gradient steps were needed. On two withheld wordings per subject, exact matches rose from 4/20 to 20/20. A control that reassigned the same answers to the wrong subjects reproduced those wrong assignments on 19/20. The solve was good at fitting supplied associations.

The hard part was **when to apply the edit**. Leaving the adapter on changed 30/42 unrelated answers. A learned subject detector combined with a token score reduced that to 0/42. A literal name check with the same token score made identical decisions. Both approaches returned the ignored subject's answer in 4/10 distractor questions. These are ten selected subjects with repeated wordings and a gate designed after observing errors. We have no estimate of the success rate on a new set of edits.

## Where the Kalman filter entered

| Step | Signal and computation | Output |
| --- | --- | --- |
| Write | [Student block 24 features and teacher text](../pk/late_collect.py) with [one projected ridge solve](../pk/late_solve.py) | A saved LoRA, always active under standard PEFT loading |
| Fit the optional detector | [Recursive least squares](../pk/late_address.py#L19) on 30 labeled subject positions and 32 negatives from student block 7 | Ten weight vectors with 57 coefficients each in the fitted basis |
| Decide once per prompt | [Scan the unedited prompt](../pk/late_address.py#L88) for a subject score of at least 0.5 and require an [estimated boost](../pk/late_gate.py) of at least six logits for the same subject's first answer token | Use the whole adapter for the line or leave it off |

For a name with coefficient vector **w**, the innovation is the training label minus the predicted label. The gain scales this residual before adding it to **w**. The state is constant in the assumed model. The estimate changes as labeled examples arrive. The noise variances were assumed, with zero process noise and unit observation variance. Prediction uses fixed weights. No inference-time filter updates, particle filter or answer denoising took place. The resulting coefficients matched batch ridge within 2 × 10⁻¹⁵ relative error. Earlier, [PoC 2](../reports/02-fusion.md) separately used recursive updates to refit a cross-model map, with no demonstrated benefit over batch fitting.

### Testing the size hypothesis

If prompts, selected rows, teacher answer strings, student, preprocessing and numerical settings are fixed, teacher size has no remaining input to either solve. The 57-dimensional detector basis comes from the student examples. LoRA width is set by 27 different target tokens. The [saved spectra](spectrum.json) show that each fitted update also has numerical rank 27, including the wrong-label control. The smallest singular values are 2.22% and 1.92% of the largest. This post hoc check measures the matrix. It does not measure the minimum rank that would preserve the model's behavior.

A prospective question is whether a larger teacher supplies **more independent, useful corrections**. Fix the student and question pool. Measure teacher-correct student misses separately from the rank required to reproduce verified answers. Compare equal-size sets matched on relation, student difficulty and answer length alongside each teacher's full set. Include an identical-label control. Vary detector dimension and adapter rank separately, holding the other fixed. Define success and allowable interference in advance, including distractors. If no rank meets both criteria, report failure. A student miss alone cannot distinguish missing knowledge from poor recall. These comparisons have not run.

A temporal systems study would additionally require a defined time axis, a changing state and an evaluation of prediction or tracking against static ridge. The present paper names the observed failure because the static pilot cannot establish temporal dynamics.

## What to inspect before submission

1. Check the [earlier held-out comparison](../reports/01-resolution.md#held-out-results) and [supervised pilot](../reports/08-answer-adapter.md) separately. The latter reuses development examples. The first study supplied the motivation, with different supervision and precision.
2. Inspect [the evidence](../reports/evidence/late-adapter.json) for the Racicot pair, the 42 controls and rotated labels. Only one prefixed question was originally correct. The four echoes include three wrong-to-wrong changes. The monotonicity argument concerns only the same edit's two scores. The pairing and spectra were examined after the original pilot.
3. Review the [write](../docs/08-answer-adapter.md), [additional probes](../docs/09-trigger.md), [boost check](../docs/10-selective.md) and [subject detector](../docs/11-address.md) in order. The later checks reused the pilot after the always-on adapter failed its preservation criterion. No speedup or independent replication has been measured.
4. Verify citations, factual aliases, equations and disclosure personally. Confirm the human author list, preferred affiliation, contact details, eligibility, conflicts and permission to redistribute any supporting data or model files. No affiliation or email was inferred for Sepehr Laal. No human sign-off is claimed.

## Venue choices

Checked 19 December 2026. Choose one review path. Recheck the call and submission form before sending anything.

| Venue | Timing and format | Fit |
| --- | --- | --- |
| [Insights at NAACL 2027](https://insights-workshop.github.io/2027/cfp) | Direct short paper by **5 February 2027, 23:59 AoE**. Four ACL pages excluding references. An ARR commitment route is available by 12 March. | Recommended for the failure analysis. Use `review.pdf`. The workshop disallows overlapping reviews and prior publication. Registration and presentation are required if accepted. The hybrid workshop is on 2 June. |
| [TrustNLP at COLING 2027](https://trustnlpworkshop.github.io/) | Tentative 5 January 2027 deadline. OpenReview opens 25 December. Four pages plus references and appendices. | Alternative on reliability. The anonymous ACL draft includes limitations and impact. Check the final COLING instructions. |
| [ACL 2027 main conference](https://2027.aclweb.org/calls/main/) | January ARR deadline 4 January 2027, reviewer registration 6 January. Four pages for a short paper. | A fresh evaluation would strengthen the case. Check ORCID, OpenReview profiles and the qualified service contributor requirement for guaranteed review. |
| [ICML 2027](https://icml.cc/Conferences/2027/CallForPapers) | Abstract 14 January, full paper 22 January 2027 AoE. Eight main pages allowed. Check the submission fee or waiver by 28 January. | `icml-review.pdf` is a format alternative. A single selected pilot is a weak basis for a general ML claim. |

The [ACL authorship policy](https://www.aclweb.org/adminwiki/index.php/ACL_Policy_on_Publication_Ethics) excludes generative tools from the author list. The named draft credits OpenAI Codex in acknowledgments. The [ACL review format](https://acl-org.github.io/ACLPUB/formatting.html) omits acknowledgments, so a nonidentifying AI assistance paragraph remains in the review draft. Retain full disclosure in any required submission fields. The [ICML disclosure policy](https://icml.cc/Conferences/2027/UseOfGenerativeAIByAuthors) calls for a separate statement detailing use and verification. See [the shared disclosure](disclosure.tex). Substantial AI assistance requires careful human review of the full work and venue rules.

## Build and verify

The named version is a preprint-style draft. Use `named.tex` to prepare that version and confirm the byline before sharing it. Use `review.tex` or `icml-review.tex` to prepare the corresponding anonymous version. The source archive contains the author's name. Keep it out of anonymous submissions.

From the repository root, with Python 3.11 or later, the first command checks the portable records using only the standard library. The next two use the project's Python environment. They replay the reported comparisons without launching models.

```sh
python3 manuscript/audit.py
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
.venv/bin/python -m pk.late_report
PK_RUN=runs/cpu-v2 .venv/bin/python -m pk.audit
```

[Figure generation](figure.py) requires Matplotlib. The [spectrum calculation](rank_check.py) requires NumPy, safetensors and the original two local adapter files under the evidence run ID. It verifies the weight hashes, then uses QR decompositions and checks against Cholesky factors. The exported [singular values](spectrum.json) let a reader check numerical rank without those local weights. See [reproduction notes](../docs/reproduce.md#ten-answer-adapter) for the original run.

```sh
.venv/bin/python manuscript/figure.py
.venv/bin/python manuscript/rank_check.py
sh manuscript/build.sh
python3 manuscript/package.py
```

Compiling needs only the TeX sources, bibliography, included styles, `pairs.pdf` and Tectonic (tested with 0.17.0). Set `TT` to its absolute path if needed. The script builds each draft in a temporary directory and checks for missing characters, overflows and reference errors. Alternatively compile `review.tex`, `named.tex` or `icml-review.tex` with LaTeX and BibTeX. Check pagination again if the compiler changes. Style sources are [ACL](https://github.com/acl-org/acl-style-files/tree/d5adc823ff0f80f98c80405ca0ab66c68e684409) and [ICML 2027](https://icml.cc/media/icml-2027/styles/icml2027.zip).

`package.py` refreshes `sources.zip` with the TeX sources, included styles, bibliography, figure, build script and editing instructions.
