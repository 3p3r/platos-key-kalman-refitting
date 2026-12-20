# Execution notes

All times in this log are UTC on 18 December 2026 unless otherwise indicated. The final sessions ran on 19 December UTC, still 18 December in Los Angeles. [Study designs](../configs/) describe planned comparisons. Actual predictions, run summaries and configuration hashes are recorded separately in [evidence](evidence/).

## Local pilot

The first pilot used FP32 CPU inference with batch one, two numerical threads, no sampling and one Qwen model in memory. The Linux guest reported about 27 GiB available before the run, 8 GiB swap free and 567 GiB disk available. PyTorch streamed BF16 tensors into FP32 storage. The pilot used the pinned 0.5B and 1.5B base checkpoints. The environment and two models occupy about 5.1 GiB together. There was no local GPU work. The abbreviated pilot run IDs predate the timestamped remote directory.

The initial eight-subject fixture in `runs/pilot` was superseded. The primary CPU pilot in `runs/cpu-v2` records early vectors before the question. The interrupted `self-d0` scoring attempt is excluded. The corrected `self-binary-d0` stage supplies the self intervention scores. Direct records and the first single-site grid used the original hooks. Later code added norm logging, live interpolation for multi-block key patches and a correction to the irrelevant-symbol control before those comparisons. The pilot inputs and original predictions were kept. New collection directories carry cache keys and reject changes in source, split bytes, precision device, model revision or prompt settings. Legacy pilot directories are read-only for further collection.

The coordinator paused at the user's request after the first 32 teacher fit groups finished. At resumption the recorded fit states and both synthetic baselines were present, and all test sets were sealed.

## Host inventory and stops

| Time | Resource | Observation and action |
| --- | --- | --- |
| 19:39–19:43 | deezx | The idle probe showed about 186 GiB RAM and an RTX 3090 with 24 GiB device memory. The root disk had only about 8% free. The isolated working area uses a 94 GiB memory-backed filesystem. The combined CPU and GPU budget still applies. A competing build appeared during setup. Only the verified project installer was stopped. |
| 20:24 and 20:29 | deezx | Two active build or test processes were using roughly 32 logical cores. No staging or model work. |
| 20:24 and 20:29 | deezg | A persistent developer environment, browser processes and Python jobs were present. No staging or model work. |

Protocol decisions use paired observations collected on the same device and precision. End-to-end training savings require a matched comparison. Model-loading time and the cost of prototype development do not establish such a saving.

## Second remote window

At 21:01 UTC the new idle check on deezx showed 185,706 MiB available RAM, 24,110 MiB free device memory, zero GPU clients, no active containers, 45 °C device temperature and no swap traffic. The system disk had 7% free and the project filesystem had 94 GiB available. The locked dependencies were installed in the isolated run area. The transfer supervisor yielded during the student checkpoint copy at 21:02:51 when a new compiler workload appeared. The partially transferred file was ineligible for use. The coordinator resumed independent local pilot scoring after checking that the transfer had exited.

## Local fit expansion

The local activation-only pilot used 256 natural subjects, separate from the 32 development subjects. Each model processed 9,800 input tokens in eight chunks. The student took 160.4 seconds and the teacher 516.1 seconds including repeated model loads. Both processed the same fixed ID order in FP32. Memory returned after each chunk and the recorded guest swap counters stayed at zero. [Fit cache summary](evidence/anchors.json) gives the revision, hashes and costs. Larger samples and the routing study remain outside the local pilot.

## GPU pilot

At 22:06 UTC the idle checks showed no compute apps or containers, 185,718 MiB available RAM, 24,110 MiB free on the RTX 3090 and no active swapping. Both small checkpoints were staged serially and verified against the pinned SHA-256 hashes. The project used its own isolated dependency overlay with the host's installed PyTorch 2.14.1+cu130 libraries in read-only use. The previous interruption affected no scored input. The student ran first, then the teacher, progressing through 1, 8 and 32 subjects. Pilot data and subsequent snapshots were copied back under `runs/deezx` with per-file digest verification.

## Development reproducibility correction

The first 4,096-fit, 512-development GPU run used variable numbers of methods per forward pass. Selection produced 62 correct answers for 11 → 10. The same method in the larger control batch got 60. There were 30 differing first lines, including Ohio changing from Columbus to Cleveland. The clean row check alone missed this. This configuration was rejected **before confirmation**. The original directories ending in `dev-4096-512-r128` remain in the local run area and are excluded from primary exports. Variable-width GPU pilot numbers are engineering diagnostics.

The corrected path pads the intervention batch to 16 using clean rows, keeps independent example prompts separate and repeats the comparison with the untouched native output. Any native discrepancy forces serial scoring for all affected methods on that prompt. It also checks the selected intervention against the control pass for every subject and refuses a mismatched result. This change uses development data only. The 1,023 natural confirmation subjects were still sealed when it was introduced.

The YAML files summarize the written designs. During review we separated the 16-, 32- and 128-dimensional settings in those summaries. The earlier PoC 1 YAML listed only the small pilot rank. The original shared protocol, executed full development map and frozen confirmation all used rank 128. The runner reads the saved freeze file for confirmation.

## What the counters measure

The CPU pilot used an AMD Ryzen 9 5950X, Python 3.12.3 and [the CPU lockfile](../requirements-cpu.lock). The GPU run `20261218-1939-small-v1` used the [remote overlay](../requirements-gpu.txt), scaled dot product attention, BF16 inference and FP64 alignment calculations. No backward pass or optimizer step ran in either study. Forward tokens include repeated prefixes during greedy decoding, selected candidate rows, padded rows and any serial fallback. No timing here compares training with distillation.

| GPU stage | Subjects | Forward calls | Forward tokens | Recorded seconds | Peak RSS / device MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fit, student | 4,096 | 17,607 | 701,731 | 172.50 | 1,926 / 976 |
| Fit, teacher | 4,096 | 19,013 | 761,724 | 247.00 | 3,928 / 2,971 |
| Direct development, student | 512 | 2,315 | 91,948 | 32.84 | 1,921 / 971 |
| Direct development, teacher | 512 | 2,593 | 103,916 | 36.92 | 3,923 / 2,966 |
| Fixed-width selection, swaps and rescue | 512 | 6,905 | 3,062,430 | 107.84 | 2,561 / 999 |
| Specialist and random banks | 512 | 6,486 | 2,648,617 | 96.74 | 2,083 / 999 |
| Confirmation native, student | 1,023 | 4,448 | 177,401 | 41.37 | 1,928 / 983 |
| Confirmation native, teacher | 1,023 | 4,803 | 192,255 | 59.44 | 3,930 / 2,978 |
| Confirmation patch and controls | 1,023 | 8,008 | 3,114,713 | 123.44 | 2,152 / 1,008 |

Direct collection includes its model loading and integrity checks where requested. Group scoring measures the prediction loop only. Wall times omit queueing, setup, rejected trials, file transfer and offline analysis. In the raw [stage logs](evidence/deezx/stages.json) the selection, swap and rescue counters accumulate within one screening process. Use the last call and token counts and sum the separate stage durations. Device memory is peak PyTorch allocation. It excludes the driver's own memory. At confirmation the clean check caused 53 batches to fall back to serial scoring.

### Handoff and limitations

The data audit contains [exact split counts and exclusions](evidence/splits.json). Synthetic generation did not preserve a rejection count. The saved identity and disjointness checks apply to accepted names. The original plans describe preferred paths. Here the ignored run directories hold activation arrays alongside per-case JSON and job records. Exported [CPU](evidence/cpu-v2/manifest.json) and [GPU](evidence/deezx/manifest.json) manifests point to portable files organized by run. These manifests hash the source tree at export. Stage records carry execution-time hashes where available. The base commit predates the uncommitted implementation, so its ID alone cannot reconstruct this work.

The GPU validation used one natural confirmation split. No synthetic test, fusion, routing, edit or preservation partition entered model evaluation. Full study budgets, a larger donor and any paid compute were outside the executed comparison. Numerical experiments on generated arrays and the actual model comparisons are labeled separately.

At approximately 22:39 UTC the host guard detected unrelated activity during the refit comparison. The project process exited after a checkpoint at 384/512 development subjects. No other workload was interrupted. The 22:45 check still found both hosts occupied. No model work moved to the user's PC.

## Resumption on 19 December UTC

Other workloads continued through the evening. At 00:19 the idle check showed 181,398 MiB available RAM, 24,110 MiB free device memory and no active swapping. All 26,941 previously copied files matched the source inventory. There were 409 completed refit case records, including 25 saved since the last chunk log. The execution sources agreed with the original log. The host ran Python 3.12.3 with NVIDIA driver 580.196.07, Transformers 4.57.6, tokenizers 0.22.2, NumPy 2.2.6, SciPy 1.15.3 and scikit-learn 1.7.2.

The project yielded twice more, around 00:20 and 00:40. Each subsequent idle check and integrity comparison preceded resumption. We recovered 444 cases at 00:40 and 504 at 01:11. The final invocation scored only eight missing subjects. All 512 results use the same sites, inputs and code. The timer for each stage records its last completed chunk. It misses some work after that checkpoint when interrupted, and includes some time re-reading saved scores on resumption. Summing the four call counters gives **at least** 5,184 forward calls and 2,181,388 tokens. Summing per-case timers over the 512 completed cases gives 94.42 s. Logged peaks were 2,090 MiB RSS and 999 MiB device allocation during refitting.

The separate neighborhood analysis used the verified direct-view arrays already on the local PC. It involved small cosine-distance matrices in 32-row slices with no model loading. All 512 per-subject overlap counts agreed with a second implementation for both preprocessing choices.

### Final wording collection

The teacher's third wording stopped after 320 subjects when another task appeared. The next verified idle window began at 01:33. Collection resumed at index 320 with the same model and configuration. Across wordings 2–5, each model processed 2,048 forward calls and 79,579 input tokens. Logged times were 25.22 s for the student and 33.53 s for the teacher. Peak allocations were 960 and 2,957 MiB respectively. Only subject states were requested for this analysis. The direct-view results came from the original development run.

The final remote inventory covered 35,788 files with SHA-256 `dca2518e6b7687946c23d3f07d7ae4872194e42beaf12f2f11cf8a1b17b0d0f1` for `checksums.json`. The local snapshot matched. To release memory-backed space, we removed just the two temporary weight copies in the private remote run after verifying matching SHA-256 hashes locally and remotely. The local model files remain available. The remote run records, dependency overlay and activation cache remain in the isolated directory. The SSH connection was closed. No other machine's work was stopped.

### Final replay

The model-free [audit](../pk/audit.py) passed on 609 CPU and 18,706 GPU evidence rows. These 19,315 records include repeated views and interventions, so the independent sample sizes are the subject counts in the reports. The retained activation arrays occupy 13,844,928 bytes in the CPU pilot run and 408,486,948 bytes in the GPU run, excluding the separate [CPU anchor cache](evidence/anchors.json). A few early pilot logs omit their PyTorch field. The pinned CPU version was 2.8.0+cpu.

Recomputing the PopQA alias checks from the generated strings and the pinned local manifest reproduced all 66,869 checked accuracy flags, including swap trials and repeated interventions. The frozen 11 → 5 intervention produced the same 512 development answer lines in selection, rescue scoring and the routing bank. The paired recall and AUROC intervals, all refit prefixes and both routing comparisons reproduced from the saved records. These checks validate internal consistency. They do not supply an independent model replication.
