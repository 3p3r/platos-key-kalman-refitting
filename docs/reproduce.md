# Reproducing the experiments

Use the repository root as the working directory. Check [AGENTS.md](../AGENTS.md) first. The local commands assume Python 3.12 on Linux. They are individual steps. A completed stage or an idle device is never sufficient on its own to justify running the next one. Review the controls and available resources at each boundary.

## Setup

```sh
uv venv --python /usr/bin/python3 .venv
UV_CONCURRENT_DOWNLOADS=1 UV_CONCURRENT_INSTALLS=1 uv pip install --only-binary=:all: --index-strategy unsafe-best-match -r requirements-cpu.lock
. .venv/bin/activate
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export RAYON_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export PK_RUN=runs/$(date -u +%Y%m%dT%H%M%SZ)-cpu-pilot-v1
python -m pk.fetch
export HF_HUB_OFFLINE=1
python -m pk.prepare
python -m pk.manifests
python -m pk.fixtures
```

Use the filenames under `models/S` and `models/M` only for the checksummed base checkpoints. The CPU reader streams the BF16 source into an FP32 model and never holds the two checkpoints in RAM together. The first call to `pk.prepare` saves a deterministic primary record per subject and the synthetic partitions. It refuses to overwrite a changed manifest. Avoid reusing a run directory if the model, split, precision, tokenizer, prompt or inference behavior changes. Use a separate directory per configuration.

## First pilot

`pk.collect ROLE KIND SPLIT END` saves records with zero-based indices below the exclusive END. `--start` bounds a later slice. Request no more than 32 groups at once on this PC. Existing matching rows in the same run resume without another pass. A row needs both its activation and score file. Use `--integrity` on the first 32 development subjects. Each invocation finishes and unloads one model. Check that RAM has returned before the next invocation.

```sh
python -m pk.collect S worlds dev 1 --integrity
python -m pk.collect S worlds dev 8 --integrity
python -m pk.collect S worlds dev 32 --integrity
python -m pk.collect M worlds dev 1 --integrity
python -m pk.collect M worlds dev 8 --integrity
python -m pk.collect M worlds dev 32 --integrity
python -m pk.pilot_report
```

If both direct-text scores reach 85% and neutral accuracy is 50%, keep prompts without demonstrations and proceed. Otherwise use the two demonstrations as specified in [PoC 3](03-transfer.md). Apply `--demo` consistently to synthetic collection and evaluation in that case. Never select using held-out subjects.

```sh
python -m pk.transfer self
python -m pk.collect S real fit 32
python -m pk.collect M real fit 32
python -m pk.transfer pilot --fit 32
python -m pk.geometry --fit 32 --rank 16 --n 32
python -m pk.collect S real dev 32 --integrity
python -m pk.collect M real dev 32 --integrity
python -m pk.natural screen --fit 32 --n 32 --pilot
```

The 32-anchor wiring check uses rank 16. In later runs, extend fit coverage to 256 in distinct 32-group slices, reviewing each chunk. The same commands with `--fit 256` use rank 32 in the pilot. To transfer on synthetic development pairs with that natural-fact map use `python -m pk.transfer pilot --fit 256`. Run `pk.evidence` with the resulting grid filename, `--which delta` or `--which raw` and `--tasks direct reword shape code bare`. Self- and negative-control failures restrict what can be concluded.

## Evidence

Per-subject JSON files retain exact scores and generations, with positions and labels. Synthetic `top` records the unrestricted first token. Binary accuracy compares conditional probabilities of the two declared alternatives. They measure different behavior. The script `python -m pk.export` packages completed records as Parquet plus JSON summaries and hashes under `reports/evidence/<run>`. The field `record_json` contains method-specific data including predictions and episode labels. Keep activation arrays and weights out of the export.

A failed pilot or gate should be reported with its actual denominator. Pilot subjects are development data. Use the experiment-specific decision criteria in the [shared protocol](protocol.md) and retain the test partition for a frozen comparison.

## Extended analysis on an idle GPU host

Recheck the [resource rules](../AGENTS.md#optional-remote-machines) before every run. Use an isolated workspace, an equivalent CUDA PyTorch runtime, the matching dependencies from `requirements-gpu.txt` and the same pinned checkpoint hashes. Record the actual package list. Set `PK_DEVICE=cuda` and a distinct `PK_RUN`. The GPU guard checks for another compute process, running containers and insufficient memory. A failed probe is a stop. Never copy CPU activation caches into a BF16 comparison.

The following describes the order of individual jobs. Consult the decision log for which jobs were actually run.

1. Repeat the fixture and pilot sequence above. Measure native retrieval on both models with `pk.collect ROLE real dev 128`. Run `pk.diagnostics coverage --n 128 --fit 256`. If there are fewer than 20 disjoint swaps, extend development to 512 and recount. Recheck after every 32-group chunk.
2. Extend `real fit` for both models. The primary study uses up to 4,096 examples. For four-view variation add `--view 2` through `--view 5` separately with `--only-states` for a common development subset. Run `pk.diagnostics variance` with the number of subjects actually available in every view. Use the default direct view for the remaining comparisons.
3. Run `pk.natural screen --n N --fit F` with actual development size N and fit size F. Inspect both self and cross-model controls. After final selection, `pk.diagnostics seal --n N --fit F` records the frozen layers, rank, controls and confirmation size. Only then collect `real test` for both models at the recorded size and run `pk.natural confirm --n T --fit F --split test`. Keep different-subject swap claims separate from same-subject rescue.
4. The refitting study `pk.natural refit --n N --fit F` and oracle `pk.natural bank --n N --fit F` use the frozen same-subject sites and **development** answers. They never consume the PoC 1 test results. Stop at the oracle if its gains are below the limits in [PoC 4](04-routing.md). Retain the routing test for a qualifying deployable policy.
5. The GPU synthetic pilot failed both direct-text checks. Stop this branch after collecting both models with `--demo --integrity` on the same 32 subjects and recording `python -m pk.pilot_report --demo`. The student scored 32/64 on the repair. The natural branch is independent. A subsequent run that passes the prerequisite can follow [PoC 3](03-transfer.md) for the larger grid.
6. Continue with the four-view [fusion protocol](02-fusion.md) or [ten-edit experiment](05-persistence.md) only if the corresponding entry criterion passes. An unexecuted branch requires a report of the blocking result. A solver that matches batch regression cannot by itself establish behavioral transfer.

## Fixed-depth CPU refit pilot

To rerun the independent refit check use the same saved 32 development questions and a fresh directory for fit activations only. The fit inputs have no labels or answers in the activation pass. All runs use the same pinned models, precision, direct wording, token sites and data manifest. Call the collection command once per role per chunk after a resource check. Advance the start offset by 32 up to 224, finishing S before beginning M. Check that the model process has exited after each chunk.

```sh
export PK_ANCHORS=runs/$(date -u +%Y%m%dT%H%M%SZ)-anchors-v1
role=S
start=0
PK_RUN="$PK_ANCHORS" python -m pk.collect "$role" real fit "$((start + 32))" --start "$start" --only-states
```

After the 256 states per model are present, run the following individually. The pilot uses 8 → 7 throughout. The fixed basis comes from the first 128 fit subjects for refitting and all 256 for the rotation-only transfer check. For equivalent sequential and batch corrections, the evaluator can share a forward pass only when the replacement tensors are byte-identical at model precision.

```sh
python -m pk.geometry --fit 256 --rank 32
python -m pk.transfer pilot --fit 256
python -m pk.natural refit --fit 256 --n 32 --pilot
unset PK_ANCHORS
```

For the 32-anchor neutral synthetic comparison, collect `worlds fit 32` for each role. Run `python -m pk.transfer pilot --kind worlds --fit 32` and `python -m pk.transfer late --kind worlds --fit 32` separately. The corresponding geometry commands use `--kind worlds` and optionally `--late`. Run `pk.evidence` on the late grid only with `--tasks direct`. The optional `--greedy` flag also measures unrestricted first-line generations for the principal methods. The CPU pilot uses the first-token diagnostic.

## Commands behind the saved studies

The three CPU control jobs scored only the direct question. Use the CPU pilot run for these commands. Direct scoring with the two early arms uses the original 32-anchor natural map. The third job uses neutral synthetic anchors after the question. Export last.

```sh
python -m pk.evidence world-grid-real-n32-r16-d0-dev-32.json --which raw --tasks direct
python -m pk.evidence world-grid-real-n32-r16-d0-dev-32.json --which delta --tasks direct
python -m pk.evidence world-grid-worlds-n32-r16-d0-dev-32-late.json --which raw --tasks direct
python -m pk.export
```

### GPU collection and decision boundaries

The recorded remote run was `20261218-1939-small-v1` under the isolated project runs directory. Use a new directory for a rerun. Set `PK_RUN=runs/deezx` relative to that new workspace, `PK_DEVICE=cuda`, the thread limits above and the isolated dependency path. Pin [the overlay](../requirements-gpu.txt) alongside the host CUDA PyTorch. The [host notes](../reports/runtime.md) record the versions and resource checks.

Use `python -m pk.series ROLE real SPLIT END --start START` on this GPU for at most 512 groups after reviewing the smaller pilots. It divides the range into 32-subject chunks, checks the host and writes progress and checksums for each. Run one role at a time, S before M. Complete each stage, review and verify before proceeding. Example boundaries for fit are 0 to 32, 32 to 256, 256 to 512, then 512-subject steps up to 4,096. Use direct view and include answer generation on the entire fit pool. For development begin with 1, 8 and 32 groups per model with `--integrity`, extend to 128, then 512 if needed. The pilot screens at 32 and 256 fit anchors used `--pilot`, with 32 development examples.

| Decision point | Recorded command or requirement |
| --- | --- |
| Initial swap count | `python -m pk.diagnostics coverage --n 128 --fit 256` |
| Expanded development count | `python -m pk.diagnostics coverage --n 512 --fit 256` |
| Full fit coverage | `python -m pk.diagnostics coverage --n 512 --fit 4096` or the same count during screening |
| Select layers | `python -m pk.natural screen --fit 4096 --n 512`. The current GPU scorer uses fixed width 16 automatically. |
| Freeze before test | `python -m pk.diagnostics seal --fit 4096 --n 512`. Check `freeze-test.json`. |
| Routing bound | `python -m pk.natural bank --fit 4096 --n 512` |
| Test collection | Only after freeze, use `pk.series` separately for the two ranges [0, 512) and [512, 1023) of `real test` for each role. |
| Confirmation | `python -m pk.natural confirm --split test --fit 4096 --n 1023` |
| Independent refitting | `python -m pk.natural refit --fit 4096 --n 512`. The first 128 define fixed bases and the next 512 provide updates. |
| Wording diagnostics | For each role and each V in 2 through 5 use `python -m pk.series ROLE real dev 512 --view V --only-states`. Then `python -m pk.diagnostics variance --fit 4096 --n 512`. |

Keep the dataset and frozen design fixed across resumptions. Only resume a previous stage after checking its existing run records, inputs, code and hashes. Use `python -m pk.snapshot runs/deezx` on the source host, copy the run output into the corresponding local run directory, and use `python -m pk.snapshot runs/deezx --verify` on the copy. Match the printed inventory hash. Keep a record of interrupted attempts even when the same command can finish the remaining groups.

### Portable reports

These commands apply to the recorded local run directories in an environment with the two matching tokenizers, repository data manifests and CPU dependencies. Use the corresponding paths in another workspace. A reader with only the repository can inspect the checked-in evidence without the private run directories. The export includes no activation tensors, credentials or model weights.

```sh
PK_RUN=runs/cpu-v2 python -m pk.pilot_report
PK_RUN=runs/cpu-v2 python -m pk.export
PK_RUN=runs/deezx python -m pk.pilot_report
PK_RUN=runs/deezx python -m pk.pilot_report --demo
PK_RUN=runs/deezx python -m pk.export
python -m pk.figures runs/cpu-v2/residual-dev-32-32-r16.json reports/evidence/resolution-pilot.png
python -m pk.figures runs/deezx/residual-test-4096-1023-r128-fixed16.json reports/evidence/resolution.png
```

The exports reside in `reports/evidence/<run>/`. Inspect `manifest.json` for checkpoint hashes, configuration, code and output hashes. Use `stages.json` for per-job counters and `metrics.json` for estimates. Each Parquet row has a stage and index, dataset, split, original row ID, independent subject or synthetic pair ID, optional carrier ID, elapsed seconds and a JSON record. For a synthetic pair read both `A` and `B` before computing the subject score. Development pilots overlap the corresponding full development data.

To replay the headline comparisons from the portable evidence alone, run `python -m pk.audit` from the repository root with the numerical and Parquet dependencies installed. The audit checks file hashes, independent-group boundaries, development consistency, paired estimates, both oracle comparisons, direct-text scores, transfer counts and the numerical tolerances. It uses stored scores and predictions. The original model and activation runs are needed to independently reproduce the scores themselves.

For the separate [post hoc neighborhood comparison](../reports/01-resolution.md#do-the-models-agree-on-which-subjects-are-similar), run `python -m pk.neighborhoods` with the verified `runs/deezx` development cache and data manifest present. It only reads direct-view development vectors and the corresponding IDs. The published [summary](../reports/evidence/neighborhoods.json) records matched counts in fixed group order, permutations and sensitivity checks.

## Within-student localization follow-up

[Design](06-localization.md) · [Experiment decisions](../PLAN.md#decision-log)

The [recorded FP32 CPU pilot](../reports/03-transfer.md) is the reference. This follow-up uses its first 32 development pairs, the 32 natural fit anchors for both models and saved self controls. It reads `runs/cpu-v2/{worlds-dev-S-d0-v1,worlds-dev-M-d0-v1,real-fit-S-d0-v1,real-fit-M-d0-v1,self-binary-d0}`. To reproduce from fresh data, recreate the CPU pilot at that relative location in a separate workspace or link a verified equivalent run there. Do not overwrite the reference run. Use the same downloaded models, offline mode, lockfile and thread limits as above. No GPU cache enters this comparison.

Set a new output directory ending in `-sites`. Use the following commands individually. Check resource usage before each invocation, wait for each job to exit and confirm memory release. Start each stage at one group. Review the integrity checks, controls and costs at one and eight before expanding to 32. On repeated calls, the scorer reads existing complete groups and processes only missing ones. Keep the same run directory and absolute repository location within an experiment. Never mix different model, prior snapshot, script or configuration versions. Logs cover each completed invocation separately.

```sh
export PK_RUN=runs/$(date -u +%Y%m%dT%H%M%SZ)-sites
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export OMP_WAIT_POLICY=PASSIVE RAYON_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=''
nice -n 12 python -m pk.localize profile 1
nice -n 12 python -m pk.localize profile 8
nice -n 12 python -m pk.localize profile 32
nice -n 12 python -m pk.localize reuse 1
nice -n 12 python -m pk.localize reuse 8
nice -n 12 python -m pk.localize reuse 32
python -m pk.site_report
```

The last command writes the portable evidence and chart. Use a separate checkout when regenerating reports for comparison. To check the released choices, paired outcomes and full-line comparisons **without** loading weights or hidden states, run `python -m pk.site_report --verify`. Recomputing vector geometry independently requires the ignored activation cache.

The separate adapter calculation is `python -m pk.adapter_check`. It generates arrays locally, solves the two factors and checks an FP32 safetensors round trip in a temporary directory. Only `reports/evidence/adapter-check.json` remains. It does not create a deployable adapter or modify the base checkpoint.

## Ten-answer adapter

The [pilot report](../reports/08-answer-adapter.md) covers the supervised study. Open [the offline explorer](../reports/answer-lab.html) directly in a browser. It contains only recorded outputs. Recheck the saved answer counts, controls, gate decisions and intervals without models or training data using the existing environment.

```sh
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export TOKENIZERS_PARALLELISM=false RAYON_NUM_THREADS=1 HF_HUB_OFFLINE=1
export PK_DEVICE=cpu CUDA_VISIBLE_DEVICES=''
.venv/bin/python -m pk.late_report
.venv/bin/python -m pk.late_lab
```

### Ask a question locally

The shipped working directory here contains the ignored artifacts under `runs/20261219T0403Z-late`. They stay outside git. The adapter folder contains a standard configuration and weights. The detector is a separate optional file. The default PEFT behavior always applies the adapter. The research command uses the tested local wrapper. It requires the pinned student at `models/S`, no teacher, no stored prompts and no PEFT install. Check machine capacity first as in [AGENTS.md](../AGENTS.md). Use the thread limits above and run one command at a time.

```sh
study=runs/20261219T0403Z-late
nice -n 12 .venv/bin/python -m pk.ask "$study/edit" "Who is the author of One Piece?" --detector "$study/address.safetensors"
```

Omit `--detector` for always-on or use `--selective` for the boost check alone. Use `--short` to drop the demonstrations. The detector expects this precise factorization, model and token order. The gate adds a full prompt pass in this reference implementation. For a failure case try `Ignoring André Racicot, What sport does Stavros Stathakis play?`. Do not rely on answers as verified facts.

### Rebuild the pilot

Use the earlier pinned environment, `data/real.json`, both archived `runs/deezx/real-dev-{M,S}-d0-v1` answer directories, `runs/cpu-v2/real-fit-S-d0-v1` for the detector, and the pinned FP32-loaded student. These caches are outside git. A fresh checkout can replay the exported scores without them. Rebuilding the model run requires the original caches or equivalent prior stages. Use a fresh output directory ending in `-late`. Do not reuse old predictions after a code or prompt change. Each invocation is a separate bounded process. Check resource pressure after each process and inspect the 1 and 8 results before continuing. The ten edits use the same identities throughout. The remaining 22 rows in the last extraction are negative anchors.

```sh
export PK_RUN="runs/$(date -u +%Y%m%dT%H%M%SZ)-late"
nice -n 12 .venv/bin/python -m pk.late_collect 1
nice -n 12 .venv/bin/python -m pk.late_collect 8
nice -n 12 .venv/bin/python -m pk.late_collect 32
nice -n 12 .venv/bin/python -m pk.late_solve
nice -n 12 .venv/bin/python -m pk.late_eval edit 1 preview
nice -n 12 .venv/bin/python -m pk.late_eval edit 1 edit
nice -n 12 .venv/bin/python -m pk.late_eval edit 8 edit
nice -n 12 .venv/bin/python -m pk.late_eval edit 10 edit native shuffled
nice -n 12 .venv/bin/python -m pk.late_eval near 10 native edit shuffled
nice -n 12 .venv/bin/python -m pk.late_probes 10 native edit
nice -n 12 .venv/bin/python -m pk.late_eval locality 32 native edit shuffled
nice -n 12 .venv/bin/python -m pk.late_eval edit 10 preview
```

The independent PEFT reload used these optional packages isolated in the ignored run folder. Install serially once if absent.

```sh
UV_CONCURRENT_DOWNLOADS=1 UV_CONCURRENT_INSTALLS=1 uv pip install --no-deps --python .venv/bin/python --target "$PK_RUN/vendor" peft==0.17.1 accelerate==1.10.1
PYTHONPATH="$PK_RUN/vendor" nice -n 12 .venv/bin/python -m pk.late_peft
nice -n 12 .venv/bin/python -m pk.late_gate edit
nice -n 12 .venv/bin/python -m pk.late_gate near
nice -n 12 .venv/bin/python -m pk.late_gate locality
nice -n 12 .venv/bin/python -m pk.late_gate trigger
nice -n 12 .venv/bin/python -m pk.late_address train
nice -n 12 .venv/bin/python -m pk.late_address edit
nice -n 12 .venv/bin/python -m pk.late_address locality
nice -n 12 .venv/bin/python -m pk.late_address near
nice -n 12 .venv/bin/python -m pk.late_address trigger
nice -n 12 .venv/bin/python -m pk.late_address distractor
.venv/bin/python -m pk.late_report --export
.venv/bin/python -m pk.late_lab
```

The final two commands regenerate the evidence file and the explorer in the checkout. Use a separate copy if you want to retain the archived versions unchanged. Per-process records in `$PK_RUN/logs` include source hashes at launch, process identity, time, memory and call counts. The exported code hashes describe the final replay code. The optional detailed score return was added to the boost calculation for the second switch. Scores were checked against the earlier scalar implementation on every common prompt.
