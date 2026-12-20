# Reproducing the two follow-up pilots

Read [the resource limits](../AGENTS.md) and [base setup](reproduce.md) first. Work from the repository root. The report replay needs no checkpoint, network or held-out data. The model runs below are separate from that replay.

## Saved evidence

```sh
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 PK_DEVICE=cpu CUDA_VISIBLE_DEVICES=""
.venv/bin/python -m unittest pk.test_chapter
.venv/bin/python -m pk.followup_report signal
.venv/bin/python -m pk.followup_report book
```

The [four-view export](../reports/evidence/four-views.json) includes all 384 loss rows, the 32 selected groups with first-line predictions, calibration matrix, forecasts and source hashes. The [span diagnostic](../reports/evidence/span-check.json) contains a post hoc decomposition. The [guide export](../reports/evidence/chapter.json) includes token IDs for the version, withdrawal and preservation checks. No base weights or editable caches are part of these exports. The replay checks reported metrics and consistency of recorded outputs. Recomputing the hidden states or independently verifying the saved predictions requires the original assets.

## Signal-processing study

[Protocol 12](12-signal.md) uses local development and fit arrays previously retrieved from deezx. It does not contact either remote machine. A full replay uses `data/real.json` plus `runs/deezx/real-{fit,dev}-{M,S}-d0-v*`. Only view 1 is needed for fit, views 1–4 for the development teacher and views 1–5 for the development student. The behavioral test uses the pinned CPU student. Base checkpoints and cache creation are described in [the original reproduction guide](reproduce.md).

The original run ID is `20261219T2025Z-signal-late`. Use a fresh folder ending in `-late` for each new run. Execute one command at a time and check resources and results before moving to the next group. The numbers are cumulative caps. Existing completed group files in the same run are skipped.

```sh
export PK_RUN="runs/$(date -u +%Y%m%dT%H%M%SZ)-signal-late"
.venv/bin/python -m pk.signal_study smoke
.venv/bin/python -m pk.signal_study fit
.venv/bin/python -m pk.signal_study 1
.venv/bin/python -m pk.signal_study 8
.venv/bin/python -m pk.signal_study 32
```

`.venv/bin/python -m pk.followup_report signal --export` replaces the portable export with the active run. `.venv/bin/python -m pk.signal_span` recomputes the sensitivity from the same cache after checking input and code hashes and replaces the span diagnostic. The first pass fits the map on 512 groups in memory, reading 32 groups at a time. The largest pooled measurement covariance is four by four.

## A document to a LoRA

The input [chapter](field-guide.txt) has one capital assertion per line. Names are single alphabetic words beginning with one uppercase letter. The exact grammar is in [chapter.py](../pk/chapter.py). Blank lines and headings are allowed. Include the `## Revisions` line even if there are no changes. Allowed lines include the following.

```text
The capital of Vorneth is Drevalis.
The capital of Halvune is Ostrevik.
## Revisions
Revise the capital of Vorneth from Drevalis to Ulmaret.
Withdraw Ostrevik as the capital of Halvune.
```

The compact compiler accepts 1–8 initial entries and up to two changes on distinct subjects. Check the ignored prose before trusting an extraction. Its inputs for fitting are the document, the pinned 0.5B student, and cached student anchor features in `runs/20261219T0403Z-late` from [study 08](08-answer-adapter.md). The older study's metadata locates the anchor cache. The document supplies all answers. The compiler does not run a teacher.

```sh
.venv/bin/python -m pk.compile_guide docs/field-guide.txt --preview
export PK_RUN="runs/$(date -u +%Y%m%dT%H%M%SZ)-guide-late"
.venv/bin/python -m pk.compile_guide docs/field-guide.txt
```

Read `$PK_RUN/compiled/editions.json` for the list of versions. The last entry selects the current adapter. Removing the only remaining assertion emits a detach operation. Replacing the document in a new invocation builds a new history. The pilot's outputs include `initial`, `change-1` and `final`. For inference, attach just one such directory to the pinned student with PEFT. Inference needs neither the source text nor an external dictionary. Previous folders and extraction caches can still contain withdrawn information. Never treat this as secure data erasure.

## Full guide experiment including controls

The original run ID is `20261219T2019Z-book-late`. [Protocol 13](13-book.md) includes a deliberately wrong-label adapter and separate rebuild. [Protocol 14](14-preservation.md) was added after observing one withdrawal failure. Use a new run folder. These commands use the exact fixture. Additional runs beyond this pilot require a new design decision.

```sh
export PK_RUN="runs/$(date -u +%Y%m%dT%H%M%SZ)-book-late"
.venv/bin/python -m pk.book collect 1
.venv/bin/python -m pk.book collect 8
.venv/bin/python -m pk.book_solve
.venv/bin/python -m pk.book local 1
.venv/bin/python -m pk.book local 8
PYTHONPATH=runs/20261219T0403Z-late/vendor .venv/bin/python -m pk.book peft 8
.venv/bin/python -m pk.book_protect solve
.venv/bin/python -m pk.book_protect known
.venv/bin/python -m pk.book_protect fresh
```

The optional loader check uses the isolated PEFT 0.17.1 and Accelerate 1.10.1 previously installed under the earlier study. Our first attempt omitted this path and failed to import PEFT before evaluating a question. The run retains that log under `attempts/`. Completed-stage costs exclude this aborted launch, analysis and report generation. `.venv/bin/python -m pk.followup_report book --export` replaces the portable chapter record with the active run.

## Manuscripts

Regenerate the two plots from the portable evidence with `.venv/bin/python manuscript/followup_figures.py` using Matplotlib. Compile with Tectonic using `sh manuscript/build-followups.sh`. Both named and anonymous versions use the same body. Use `python3 manuscript/package.py signal` or `python3 manuscript/package.py book` to recreate each editing archive. The archives contain author information. Only the review PDFs are designed to omit the author name.
