# Practical implementation plan for the research experiments

This plan extends the existing scripts so the team can run Experiments 1–5 reliably on Cook. It keeps the code small
and leaves room for additional watermark algorithms. The commands below are proposed interfaces, available after
their corresponding phases are implemented.

Implement the four phases in order. Each phase includes a complete copy-paste implementation prompt referencing
this document. A phase must leave usable, tested functionality; do not wait until Phase 4 to test training on Cook.
Implementation does not authorize expensive experiment submission or publication of real artifacts.

## Research scope

| Experiment | Training | Evaluation |
|---|---|---|
| 1. Privacy–detectability–utility | Clean/watermarked students; standard and private training | Base student, utility, watermark evidence, clean/wrong-key controls |
| 2. Verifier evidence budget | Reuse Experiment 1 models | Evidence curves across many complete answers |
| 3. Training dynamics | Save snapshots during Experiment 1 | Selected checkpoints, loss, utility, actual epsilon |
| 4. Clipping versus noise | Add clipping-only and noise-only runs | Compare with matched standard/full-private runs |
| 5. Watermarked fraction | Constant-size 0%, 25%, 50%, 100% mixtures | Standard and a selected private setting |

The intended full core matrix is clean/watermarked × standard/epsilon 8/3/1 × seeds 0/1/2: 24 students.
Start with one seed, then expand. The original base student is evaluated separately without training.

Experiments 1–3 share a recipe and models. Experiments 4–5 reuse endpoints when their complete training
configurations match. Implementing additional watermark algorithms is a later study; the first five need only KGW.

## Keep the useful existing structure

- Extend `student/train.py`, `student/generate.py`, `teacher/generate.py`, `detect.py`, and `upload.py`.
- Preserve shared prompting in `config.py`, tokenizer checks, answer-only loss, and saved response token IDs.
- Preserve deterministic sampling, atomic checkpoints, privacy-accountant recovery, locks, and completion markers.
- Keep useful current commands, without extensive compatibility machinery for obsolete pilot runs.
- Use plain Python, argparse, and JSON. Add helpers only when they remove duplication.
- Keep datasets, adapters, checkpoints, and generations out of Git.

Suggested additions, not a mandatory directory template:

```text
experiments.py              expand recipes, select runs, submit, inspect status
experiments/specs/
    core.json               Experiments 1–3
    mechanisms.json         Experiment 4
    mixtures.json           Experiment 5
hf_data.py                  pinned HF JSONL access and local test inputs
watermarks.py               small algorithm interface and name lookup
kgw.py                     existing implementation
mix_data.py                 deterministic paired mixtures
evaluate.py                 coordinate generation, detection, and utility
aggregate.py                combine results into CSV
pipeline.py                 run the next incomplete operation
cluster/pipeline.sbatch     one resumable Cook worker
```

The recipe directory need not be a Python package. Use `python experiments.py ...` as the small command interface.

## Configuration and identity

Keep one user-edited recipe with lists of scientific choices, generated training configurations for individual
models, and separate evaluation configurations. A manifest is simply a saved JSON configuration.

Training identity includes pinned data/model revisions, prompt/tokenizer settings, training subset/mixture, optimizer,
schedule, privacy mechanism, clipping/noise parameters, LoRA settings, seed, and training duration. Generate a readable
name with a short canonical hash, store the full hash, and check for collisions. Record Git commit and dirty status
as provenance and explicitly define how code changes are handled on resume.

Generation identity includes checkpoint, evaluation questions, sampling, seed, and answer length.
Detection identity includes generation identity, watermark/key, thresholds, and evidence budgets.

Adding a detector budget must reuse both the trained model and compatible generations. Changing generation sampling
may regenerate answers but must not retrain the model. Snapshot frequency and output repository names must not
create a different training identity.

## Decisions before expensive experiments

- Pilot the training size, KGW strength, epochs, privacy delta, batch size, and checkpoint timing.
- Select one substantive capability benchmark or fixed answer-quality scoring protocol before claiming capability
  retention. Clean-reference NLL is useful; length/repetition are diagnostics rather than capability measures.
- Prepare clean validation reference answers explicitly: current question preparation discards human answers.
  Pin training, validation, detector-calibration, and final evaluation inputs on HF.
- Start with two intermediate milestones plus the final model. Use a smaller fixed evaluation set at intermediate
  snapshots and larger evidence collection for final models. Measure actual generation cost before expanding.
- Treat the user's one-physical-node-per-person restriction as binding. Four one-GPU array tasks can occupy four
  nodes, so an array `%4` alone is insufficient. Phase 4 uses one active worker per person by default.
- Active recovery files stay in persistent Cook home storage. HF stores completed results. Every teammate caches
  pinned inputs from the login node once. Test compute-node HF connectivity rather than assuming it.

---

## Phase 1 — Recipes, HF inputs, and a small watermark interface

### Outcome

A short JSON recipe expands into reproducible saved run configurations. Q&A inputs load from pinned HF files.
KGW is selected through a small interface with identical numerical behavior.

### Required work

1. Add `experiments.py expand <spec>` with validation, deterministic ordering, readable names, and optional
   configuration output. Support `--seed` and `--run-id` selection; avoid a generic filtering language.
2. Provide `core.json` for clean/watermarked × standard/epsilon 8/3/1 × three seeds. Add small mechanism/mixture
   examples. Missing real HF revisions must be obvious placeholders rejected by execution validation.
3. Implement separate training/generation/detection identities. Save exact resolved values and provenance.
   Identify duplicate equivalent training configurations across recipes so they can be reused.
4. Add `hf_data.py` for the JSONL files actually used here: dataset repo + exact commit + filename, offline cache,
   and local paths for tests. Check required fields, duplicate question IDs, and missing inputs. Do not implement
   arbitrary dataset backends.
5. Document or implement explicit cache preparation with pinned model/data revisions. Compute jobs read the cache;
   they must not repeatedly download inputs.
6. Wire the helper into teacher question loading, student training data, and student evaluation question loading.
   Preserve useful direct CLIs.
7. Add a small watermark interface for generation processors and detection methods. A name-to-implementation
   dictionary is enough. Keep KGW in `kgw.py` and preserve seeds, processor order, token handling, and deduplication.
   Allow future algorithm-specific statistics; do not require every algorithm to have green counts or z-scores.

### Acceptance checks

- Core expansion produces 24 unique runs; selecting seed 0 produces eight.
- Expansion and hashes are deterministic. Training input/epsilon changes training identity.
- Adding a detector budget changes neither training nor generation identity.
- Pinned HF and local inputs load; unavailable offline revisions fail clearly.
- Fixed-token KGW parity tests reproduce existing masks and scores.

### Copy-paste implementation prompt

```text
Implement Phase 1 of IMPLEMENTATION_PLAN.md completely. Read the full document, CLAUDE.md, README.md, config.py,
kgw.py, teacher/generate.py, student/train.py, student/generate.py, detect.py, prep_eli5.py, and upload.py first.
Inspect the worktree and preserve unrelated user changes.

Follow the small-script design: experiments.py JSON recipe expansion; separate training/generation/detection
identities; saved resolved configurations; exact-revision HF JSONL access, offline cache, and local test paths;
and a minimal watermark interface preserving KGW numerical behavior. Wire data loading into existing teacher
and student entry points. Provide core/mechanism/mixture recipes without inventing real input revisions.
Preserve useful direct CLIs.

Complete Phase 1's focused tests and acceptance checks. Update README.md with actual implemented commands.
Do not implement later phases, submit real jobs, or publish artifacts. Report changed files, test results,
commands, and real input values still needed.
```

---

## Phase 2 — Training mechanisms, snapshots, validation, and mixtures

### Outcome

The existing trainer supports the four research mechanisms, faithful restart, stable LoRA snapshots, clean-reference
validation NLL, and deterministic question-matched mixtures.

### Required work

1. Add explicit modes `standard`, `clip_only`, `noise_only`, and `dp`. Retain `--dp` as an alias if unambiguous.
2. Define the gradient operations precisely:
   - Standard: no per-example clipping or mechanism noise. Optional global clipping is a separate explicit setting;
     document the current global-clipping default and make comparisons consistent.
   - Clipping-only: the same per-example clipping threshold/operation as full DP, with zero mechanism noise.
   - Noise-only: no per-example clipping, with the matched full-DP run's absolute Gaussian noise on the summed
     gradient, followed by the same expected-batch-size normalization. Save the matching reference parameters.
   - Full DP: per-example clipping, calibrated Gaussian noise, and consistent accounting.
   Clipping-only/noise-only have no formal DP label. Use distinct names for watermark delta and privacy delta.
3. Keep explicit AdamW settings and describe private AdamW accurately. Do not add optimizer infrastructure or change
   defaults without a scientific reason.
4. Preserve answer-only loss, deterministic Poisson sampling, microbatch accumulation, and refusal to cut off target
   answers. Validate dataset size, sample rate, and positive batch/microbatch parameters before training.
5. Extend existing atomic recovery files with training identity and pinned input revisions. Preserve adapter,
   optimizer, scheduler, step, CPU/CUDA RNG, and accountant state. Retain the previous recovery checkpoint.
6. Save atomic independently loadable snapshot adapters at selected milestones. Metadata records step, expected
   epoch progress, validation loss, target/actual epsilon, sample rate, clipping norm, noise multiplier, training
   hash, and code provenance. Do not store optimizer state in every evaluation snapshot.
7. Calibrate noise for the complete planned duration. Record growing cumulative epsilon at intermediate snapshots.
   Document empty-Poisson-batch accounting and verify resume does not reset expenditure.
8. Add clean validation answer NLL using disjoint references and shared prompts. Preserve training RNG around
   validation so changing validation frequency does not change training. Document validation data's privacy scope;
   do not adapt training to confidential validation measurements without revisiting the privacy claim.
9. Write one `training_metrics.jsonl` for step, loss, learning rate, timing, validation, and privacy progress.
10. Add `mix_data.py`: join clean/watermarked sources by question ID, verify questions/token compatibility, select
    one constant-size common set, and create nested watermarked subsets with a seed. Support 0/25/50/100%, record
    actual counts including rounding, and preserve source revisions/provenance. Validate split separation.
    Prepare mixture files for HF publication without publishing real artifacts during implementation.

### Acceptance checks

- Tiny numerical tests verify clipping, absolute noise scale, and normalization for all modes.
- Interrupted/resumed training matches an uninterrupted tiny run within documented tolerance, including accountant
  state. Validation does not perturb training RNG.
- Snapshots load independently, record monotonic epsilon, and cannot silently overwrite different content.
- Final epsilon matches the accountant calibration tolerance.
- Mixtures are deterministic, nested, constant-size, question-matched, and traceable.

### Copy-paste implementation prompt

```text
Implement Phase 2 of IMPLEMENTATION_PLAN.md completely, assuming Phase 1 is complete. Read the plan, CLAUDE.md,
README.md, and current training/data code first. Preserve unrelated changes.

Extend student/train.py with standard, clip_only, noise_only, and dp using the exact mechanism semantics in
Phase 2. Keep explicit AdamW settings and accurate privacy labels. Preserve deterministic sampling, answer-only
loss, microbatching, atomic checkpoints, and accountant/RNG restoration. Add a few stable atomic LoRA snapshots,
disjoint clean-reference validation NLL without changing training RNG, and one training metrics JSONL.

Implement mix_data.py for constant-size paired clean/watermarked datasets with deterministic nested selections,
actual fraction counts, and pinned-source provenance. Add Phase 2's focused numerical, resume, snapshot,
validation, and mixture tests. Update actual CLI documentation and run a small local smoke case.
Do not implement later phases, submit expensive jobs, or publish real artifacts. Report tests, commands,
compatibility changes, and input/compute limitations.
```

---

## Phase 3 — Evaluation, utility, evidence curves, and HF results

### Outcome

Evaluate saved models without retraining. Reuse complete generations for different detector budgets, measure a
concrete utility task, and combine results into a research table.

### Required work

1. Add a small `evaluate.py` coordinating existing generation/detection scripts for base, selected snapshots, and
   final models. Evaluate the base student once per generation setup and reference its output explicitly.
2. Extend `student/generate.py` for snapshot selection and resumable complete held-out answers. Preserve token IDs,
   EOS, question IDs, checkpoint identity, and generation settings.
3. Extend `detect.py` with deterministic 1K/5K/10K/50K evidence budgets. Fix question and within-answer event order,
   preserve global pooled KGW pair deduplication, and skip prompt-to-answer transitions.
4. Label evidence units correctly: 50K unique detector pairs is not necessarily 50K raw generated tokens. Report
   raw response tokens consumed and eligible pairs, score/p-value where supported, threshold result, questions
   consumed, partial last-answer detector consumption, and insufficient-evidence status. Keep stored answers intact.
5. Include correct/wrong-key, clean-distilled, and base controls. Report fixed thresholds with empirical clean
   behavior. Threshold calibration, if used, must use a separate calibration partition from final reporting.
   Repeated budget measurements are correlated; do not interpret them as independent tests.
6. Start uncertainty reporting with recorded question-order permutations at fixed budgets and variation across
   training seeds. Label order sensitivity separately from training variability. Recompute deduplication for every
   sampled evidence stream. Do not mandate ordinary bootstrap of globally deduplicated pairs or present resampling
   as newly collected independent evidence. Add bootstrap only with a justified estimator.
7. Utility always uses full responses. Report clean-reference NLL plus length, EOS/truncation, and repetition.
   Implement one substantive capability evaluator chosen before scientific rollout, as a direct function/command.
   Pin its dataset and scoring protocol. No evaluator registry is needed.
8. If a capability task has not been chosen, complete independent evaluation work and mark that evaluator
   unconfigured. Do not invent a metric or claim diagnostics prove preserved capability. Experiment 1 remains
   scientifically incomplete until the substantive utility protocol is chosen and implemented.
9. Keep intermediate evaluation small; collect larger evidence budgets for final models first. Mark unavailable
   budgets rather than repeating answers. Support compatible generation extension without altering completed rows.
10. Add `aggregate.py` producing one `summary.csv` with model/run, seed, checkpoint, actual/target epsilon, utility,
    detector settings/budget, pinned inputs, and HF references. Show missing/failed runs and deduplicate reused models.
11. Use one per-evaluation `summary.json`, complete `generations.jsonl`, and training metrics JSONL. Avoid mandatory
    overlapping output formats.
12. Extend `upload.py` to publish completed adapters, selected snapshots, generations, summaries, and configs privately.
    Use an explicit allowlist after writers stop; exclude locks, temporary files, and rolling recovery checkpoints.
    Record the resulting HF commit. Repeating publication must be safe. Mock network calls during implementation.

### Acceptance checks

- Exact counts and deduplication match tiny hand-computed examples; saved answers never change across budgets.
- Adding budgets reuses training and compatible generations; resume skips completed question IDs.
- Wrong-key/clean controls, insufficient-budget status, and order-sensitivity reporting work.
- Utility receives full responses; the selected capability scorer has a known-result test.
- Aggregation combines seeds without hiding missing runs or duplicating reused model endpoints.
- Upload planning excludes temporary/recovery files and never declares incomplete results complete.

### Copy-paste implementation prompt

```text
Implement Phase 3 of IMPLEMENTATION_PLAN.md completely, assuming Phases 1–2 are complete. Read the plan,
CLAUDE.md, README.md, student/generate.py, detect.py, upload.py, and the new config/snapshot code first.

Extend existing scripts and add only small evaluate.py/aggregate.py helpers as needed. Support base/final/selected
snapshot evaluation, resumable complete answers, exact ordered eligible-event curves, raw-token collection costs,
correct/wrong-key and clean controls, question-order sensitivity, and cross-training-seed aggregation. Follow
Phase 3's uncertainty/calibration rules. Reuse training and generations when only detection settings change.

Implement clean-reference NLL and answer diagnostics, plus the selected substantive capability evaluator if
specified. If that scientific choice is missing, finish independent work and report the unmet utility gate;
do not substitute diagnostics for capability. Extend private HF uploads with a safe completed-artifact allowlist.
Add focused Phase 3 tests, document actual commands, and run local smoke evaluation. Do not submit expensive jobs
or publish real results. Report implementation completeness and remaining scientific choices.
```

---

## Phase 4 — Balanced assignments and one unattended Cook worker per person

### Outcome

One command submits a person's assigned runs. A single worker executes them in sequence, survives Cook time limits,
and progresses through training/evaluation/upload. After Slurm accepts the job, the laptop may be closed.

### Default resource design

Use one active one-GPU allocation per person on one physical node. Each person's six core configurations form a saved
ordered work list. The worker processes that list sequentially. Four teammates can run four students concurrently.

This default does not promise four simultaneous students per person. It satisfies the stated one-node restriction
and avoids introducing a multi-GPU worker manager. Faster per-person concurrency is an optional later extension.

### Required work

1. Add `experiments.py submit <spec> --shard-index I --num-shards N`, dry run, and single-run/seed selection.
   Sort unique training configurations and assign round-robin by index modulo teammate count. Twenty-four core runs
   give exactly six per person. Freeze assignments at submission; do not reassign active work when a recipe changes.
   Counts are balanced, although runtimes can differ.
2. Submit one `cluster/pipeline.sbatch` worker with `--nodes=1 --gres=gpu:1 --ntasks=1`. Record the accepted job ID.
   Preserve module/venv setup, fp32 defaults, and repository hardware guidance including the known broken-node exclusion.
3. Add `pipeline.py` to execute the next incomplete operation in the saved list. Use validated artifacts as completion
   evidence: training DONE/adapter, snapshot metadata, completed generations, evaluation summary, upload receipt.
   A small atomic `status.json` records current operation and last error; no large state-machine framework.
4. Check exact model/data caches, packages, persistent storage, and Slurm before submission. Keep checks as helper
   functions rather than a broad preflight subsystem.
5. Provide a short opt-in Cook smoke script for timeout signal, checkpoint/resume, chosen continuation mechanism, and
   compute-node HF upload. Do not claim fully unattended operation until those behaviors have been tested.
6. Prefer requeue of the same worker if permitted. Otherwise test a single continuation submitted with an `afterany`
   dependency on the current allocation, so the successor starts only after predecessor resources are released.
   Verify nested submission is permitted. Persist successor identity and never submit multiple successors.
   If neither method works, report the limitation; do not silently claim continuation support.
7. Use at least ten minutes' warning in real jobs unless measured safe-boundary/checkpoint time supports another
   margin. Signal the child stage, wait for safe exit and lock release, then arrange continuation. Preserve partial
   generation recovery and exact training/accountant state.
8. Finish one operation/run, then take the next assigned item. Exit after all are complete. Unexpected OOM/configuration/
   training failures are recorded clearly without endless retries; continue other independent runs when safe.
   Allow explicit failed-run retry.
9. Test HF connectivity from compute nodes. If available, upload completed results and record receipts. If unavailable,
   finish local computation and report pending uploads plus a short login-node upload command. Do not mark durable HF
   publication complete. Resolve this limitation before claiming fully unattended publication.
10. Add brief `experiments.py status <spec>` using artifacts/status and optionally Slurm. No persistent coordinator
    runs on the laptop or login node. Recovery stays in persistent home storage; never manipulate CUDA_VISIBLE_DEVICES.
11. Prevent or warn about duplicate active workers for the same local assignment. Support combining selected recipes
    into one saved work list with equivalent training runs deduplicated; sequential experiment waves remain the default.
12. Finalize recipes with validated real inputs and pilot choices. Do not fabricate revisions or scientific decisions.

### Acceptance checks

- Twenty-four configurations are covered exactly once, six per teammate, with frozen assignments.
- Dry run prints one active allocation, one node, one GPU, assignments, and the exact sbatch command.
- Simulated interruption/resumption finishes the list without retraining completed models or repeating valid evaluation.
- Mocked Slurm tests verify single-successor dependency/requeue commands; a short Cook smoke verifies real behavior.
- Status distinguishes compute complete, upload pending, fully complete, and failed.
- Checkpoint continuation preserves sampling position and actual epsilon.

### Copy-paste implementation prompt

```text
Implement Phase 4 of IMPLEMENTATION_PLAN.md completely, assuming Phases 1–3 are complete. Read the plan,
CLAUDE.md, README.md, existing sbatch scripts, and current config/training/evaluation code first.

Implement Phase 4's conservative one-worker-per-person design: balanced sorted round-robin assignments, frozen
work lists, one node/one GPU/one task per worker, sequential assigned runs, artifact-based pipeline.py, small atomic
status, dry-run submission, and brief status commands. Preserve Cook module/venv and hardware guidance.

Provide an opt-in short Cook smoke test. Prefer tested same-worker requeue; otherwise use one tested dependent
continuation that cannot overlap the preceding allocation. Never assume array %4 enforces one physical node.
Check caches, signals, checkpoint/resume, duplicate prevention, and compute-node HF connectivity. Preserve local
outputs and report pending uploads if connectivity is unavailable. No login-node daemon, node-local recovery,
CUDA_VISIBLE_DEVICES changes, or unlimited unexpected-error retries.

Add focused assignment/submission/continuation/completion/resume tests and update actual commands. Do not submit
expensive experiments. Report local test results, remaining opt-in Cook smoke commands, and unverified behavior.
```

---

## Optional extensions after the first results

### More simultaneous runs per person

If policy permits four GPUs across any nodes, an array with four concurrent one-GPU tasks may be suitable after
continuation testing. If one physical node is mandatory, parallel runs require one allocation on one node with
Slurm-managed GPU isolation for child steps and administrator-approved resource settings. Implement this only when
the single-worker pilot shows a real need. Do not manipulate physical GPU IDs manually.

### Additional watermark algorithms

Choose the exact algorithm, authoritative implementation, compatible tokenizer/model, parameters, and detector.
Add it behind the small interface with reference parity tests and a separate algorithms recipe. Support its own
evidence units/statistics rather than forcing KGW semantics. The first five experiments need only KGW.

### More statistics or stronger utility

Add justified bootstrap estimators or additional benchmarks/judges when pilot results demonstrate a need.
Record scorer versions, datasets, seeds, and cost. Three training seeds do not establish precise extreme-tail
false-positive rates.

## Rollout and operation

1. Each teammate caches pinned models/data once from the login node.
2. Verify clean/watermarked teacher HF data, validation references, calibration inputs, and held-out questions.
   If teacher data is missing, use existing teacher generation/filter/upload scripts first.
3. Run local tests, a short Cook continuation test, and one tiny complete pipeline.
4. Pilot seed 0 of the core matrix; inspect utility, controls, actual epsilon, runtime, memory, and snapshot cost.
5. Freeze substantive utility and scientific settings, then run remaining core seeds and aggregate Experiments 1–3.
6. Select matched mechanism/mixture settings from those results; reuse identical endpoints.
7. Run Experiments 4–5 and aggregate the research results.

Target commands after implementation:

```bash
python experiments.py expand experiments/specs/core.json
python experiments.py submit experiments/specs/core.json --seed 0 --dry-run
python experiments.py submit experiments/specs/core.json --shard-index 1 --num-shards 4 --dry-run
python experiments.py submit experiments/specs/core.json --shard-index 1 --num-shards 4
squeue -u "$USER"
# Once Slurm confirms acceptance, log out and close the laptop.
python experiments.py status experiments/specs/core.json
python aggregate.py experiments/specs/core.json
```

Success means five reproducible experiments using existing scripts plus a few helpers: interruptions preserve
training/privacy state, complete answers support utility and detection, HF artifacts retain exact provenance,
and future algorithms can be added without rebuilding training or orchestration.
