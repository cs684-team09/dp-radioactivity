# dp-radioactivity

CS684 team project: does a KGW text watermark survive distillation into a student model
("radioactivity"), and does training the student with DP-SGD change that?

- **Teacher:** SmolLM2-1.7B-Instruct answers ELI5 questions, with a KGW watermark at several strengths (δ = 0, 1, 2, 4).
- **Student:** SmolLM2-360M-Instruct, fine-tuned (with DP-SGD) on those answers.

The repository includes teacher generation, student training, watermark evaluation, and a recipe-driven Cook
pipeline. Experiment choices belong in JSON recipes or command-line overrides; Python does not select a special
experiment profile.

## Score checkpoint answers against a clean teacher

`quality_job.py submit` runs the full evaluation on Cook when the training outputs are already on that
account's persistent storage. It uses the recipe's checkpoints and results repo. The first submission
caches the judge and encoder on the login node. A one-GPU worker generates clean references, runs
Qwen2.5-7B-Instruct through the module's CUDA `llama-server`, runs BERTScore on CUDA, and publishes
both reports to `answer-quality/<worklist-hash>/` in the existing private results repo. A timeout
warning requeues the worker if it made durable progress. The judge cache stays on Cook.

After loading the Cook module and activating `cs684`, install `bert-score==0.3.13` in that environment once.
Use a passing requeue smoke receipt for this checkout. For the four ten-epoch runs, submit with:

```bash
study=runs/eli5-kgw-d4-360m-fixed-eps-10epochs
HF_HUB_OFFLINE=0 python quality_job.py submit \
  --spec "$study/spec.json" --runs-root "$study/students" \
  --out "$study/answer-quality" \
  --cook-proof runs/cook-smoke-quality/cook-proof.json
```

The default scores the questions shared by the saved generations. Add `--n-prompts 500` and use
a new output directory, such as `--out "$study/answer-quality-500"`, to score 500 questions per
checkpoint. This extends the student answer collections using the saved adapters and the original
decoding settings, reuses existing answers, and generates the clean references for the same
500 prompts. The quality job publishes its two scoring reports.

Add `--parallel` to generate references once, then submit a separate one-GPU Slurm job per
configuration. The default is up to four active GPU workers. Use `--max-parallel N` to choose
a lower limit if needed. Workers save their own scoring progress and requeue
independently. Once every worker succeeds, a CPU job verifies that they scored the same questions,
combines their reports, and publishes them to the same private results repo. For example:

```bash
HF_HUB_OFFLINE=0 python quality_job.py submit \
  --spec "$study/spec.json" --runs-root "$study/students" \
  --n-prompts 500 --parallel --max-parallel 4 \
  --out "$study/answer-quality-500-parallel" \
  --cook-proof runs/cook-smoke-quality/cook-proof.json
```

The output directory's `submission.json` lists the Slurm job IDs. Per-worker reports and caches
live under `workers/<run-id>/`. The combined reports and upload receipt are in the output directory.

If compute-node Hugging Face access fails, the worker keeps the reports and prints a login-node upload
command in serial mode. Retry publication with `HF_HUB_OFFLINE=0 python quality_job.py publish --out <output-directory>`.

### Run the scorers separately

`checkpoint_quality.py` compares saved base, snapshot, and final answers on the same questions.
It reports teacher-explanation agreement from an independent LLM and BERTScore precision, recall,
and F1. It reuses completed generation artifacts, so student adapters and GPUs are unnecessary for
the scoring step. For a Hugging Face download, keep each run's `evaluation_index.json` and the saved
evaluation directories, including their configs, completion markers, answers, and summaries.

Use clean teacher answers with the same `question_id` and `question` text as the student generations.
The JSONL also needs an `answer` field. The prepared `eval_heldout.jsonl` is questions only and
`validation.jsonl` is a different split. If teacher answers for these held-out questions are missing,
generate them once. For the prepared δ=4 study, the following runs on Cook from the repository root
after the study's inputs have been cached. Use 128 for the intermediate checkpoint comparison, or
500 to support the full final-model comparison.

```bash
mkdir -p logs
env -u HF_REPO SBATCH_EXCLUDE=cook033,cook034 sbatch teacher/generate.sbatch \
  --run-dir runs/heldout-clean-teacher \
  --prompts cs684-team09/eli5-smollm2-1.7b-kgw-train10k-val1k-eval1k \
  --prompts-revision 62497cf8aee81a3cf3782ec3fd4535455ae724b0 \
  --prompts-filename eval_heldout.jsonl \
  --model-revision 31b70e2e869a7173562077fd711b654946d38674 \
  --student-revision a10cc1512eabd3dde888204e902eca88bddb4951 \
  --delta 0 --n-prompts 500
```

Wait for the teacher's `DONE` marker. Use `runs/heldout-clean-teacher/generations.jsonl` as the
reference input. The scorer also accepts a pinned HF dataset reference JSON or a dataset repo with
`--reference-filename` and `--reference-revision`.

Run scoring in an environment with PyTorch and `bert-score==0.3.13`. The default is a
revision-pinned RoBERTa-base on CPU. For judge scoring, start an independent OpenAI-compatible
chat-completions endpoint that supports JSON object output. Set `ANSWER_JUDGE_API_KEY` in the
environment if the endpoint requires authentication. The command sends the question and both
answers to the selected endpoint. A local endpoint keeps that evaluation on your machine.

```bash
python -m pip install 'bert-score==0.3.13'

run=runs/path/to/student-run
refs=runs/heldout-clean-teacher/generations.jsonl
judge_model=YOUR_SERVED_MODEL
python checkpoint_quality.py --run "$run" --references "$refs" \
  --judge-url http://localhost:11434/v1 --judge-model "$judge_model" \
  --limit 5 --out runs/quality-pilot
```

Remove `--limit` to score every question shared by the selected checkpoints. Omit `--checkpoints`
to score all indexed targets. For a 3-vs-10-epoch comparison at the same final ε, give both run
directories with repeated `--run` and use `--checkpoints final`. Use `--metrics bertscore` to
score without an endpoint, or `--metrics judge` to skip the embedding model. The BERTScore model
can be cached beforehand with `hf download FacebookAI/roberta-base --revision e2da8e2f811d1448a5b465c236feacd80ffbac7b config.json model.safetensors vocab.json merges.txt tokenizer.json tokenizer_config.json`.

The output directory contains `summary.json` with checkpoint-level results and input identities,
and `per-answer.csv` with one row per checkpoint and question. Rerun with the same output directory
to reuse completed judge requests. The judge uses scores 0 for a materially different or contradictory
explanation, 1 for partial agreement, and 2 for preservation of the teacher's essential explanation.
It also flags plausible alternatives and questionable references. BERTScore flags any pair where its
tokenizer truncates either answer. Interpret both measures as agreement with the teacher. The reports
are written locally.

## Core study: one delta per teammate, four configurations each

`experiments/specs/core4-grid.json` now contains **one dataset (currently delta 2)**. It expands to standard training
and DP epsilon 8, 3, 1: four configurations. Keep the epochs, generation and evaluation settings the same for
all teammates. Each person edits their own copy of the one dataset entry. No team shard numbers are needed.
The original full matrix is four such recipes, one each for delta 0, 1, 2, 4 (16 trained configurations).

Choose the matching dataset name, watermark `parameters.delta`, and `data.repo_id`/`data.revision` together:

| Delta | Dataset name | Raw filtered HF dataset | Pinned raw revision |
| --- | --- | --- | --- |
| 0 | clean | cs684-team09/eli5-1.7b-kgw-delta0 | cc49744ea38d27346ae91a6d31b853b1de783141 |
| 1 | kgw-d1 | cs684-team09/eli5-1.7b-kgw-delta1 | 459cea4ef94dac19f73e83be4abd6bc57b3961bd |
| 2 | kgw-d2 | cs684-team09/eli5-1.7b-kgw-delta2 | 6d4d9e090d664d8dd3a94898be9edc61ea7cadf3 |
| 4 | kgw-d4 | cs684-team09/eli5-1.7b-kgw-delta4 | e123492768de85a64854f298638f62da54515352 |

Use `filename: "train.jsonl"`. These are **already filtered, aligned teacher answers**, rather than the raw
`generations.jsonl`. Do not train on the entire file and then reuse its final rows for validation.

All four teammates use the same `results_repo`, currently `cs684-team09/eli5-kgw-dp-students-360m-n10k-e2-s0`, a **private model repo**.
Choose a new results repo for a distinct study so its completed configurations are not mixed with another study.
The results name describes ELI5, KGW watermark inheritance under DP, the 360M student, 10,000 training examples,
two epochs and training seed 0. It covers all teammates' deltas and all four training settings. Change the name
if those study settings change. The prepared-data name records the 1.7B teacher and the 10k/1k/1k splits;
those same inputs can be reused across different student training settings.

`output_repo` and `output_repo_prefix` stay null. The new `results_repo` publishes each completed configuration
into its own folder in the shared repo, rather than creating a repo per configuration.

### 1. Prepare data using a CPU batch job

The former manual `make_splits.py` procedure is now integrated as `experiments.py prepare`.
It downloads the four pinned filtered `train.jsonl` sources and their small `config.json` files on the login node.
With no evaluation input supplied, it also resolves the original `sentence-transformers/eli5` dataset to an exact
HF commit and caches its `pair/train` parquet shards. No corpus is parsed on the login node.
It then submits a CPU-only Slurm job to check alignment/checksums and create:

- First 10,000 matched questions per delta for training.
- Next 1,000 clean delta-0 answers for validation (disjoint from training).
- The established 1,000 held-out questions, selected using the same deterministic `prep_eli5.py` logic and verified
  against their established checksum. It creates these automatically when no existing evaluation input is supplied.

The source contains 11,186 matched rows; the remaining 186 rows are unused by the default split.
`--train-size` and `--validation-size` control the split sizes. A tokenizer/model is not run during this preparation.
The compute job publishes the splits and teacher metadata into a private **dataset repo**, then writes a recipe
with their exact HF commit. No source teacher dataset is modified. The prepared-data repo contains all four deltas and can be reused by the team. Coordinate one preparation/publication
when sharing this destination, then reuse its pinned references; use a different repo for different split sizes. Retain `prepared-data/` locally if publication fails.

On the login node, after loading the documented Cook module/venv and authenticating to HF:

```bash
# Edit core4-grid.json to contain your assigned delta first.
# The data repository name records the teacher and split sizes.
HF_HUB_OFFLINE=0 python experiments.py prepare experiments/specs/core4-grid.json \
  --out runs/core4/prepared.json \
  --data-repo cs684-team09/eli5-smollm2-1.7b-kgw-train10k-val1k-eval1k
```

No separate `prep_eli5.py` command is needed. The CPU job creates its held-out file under
`evaluation-source/eval_heldout.jsonl`, beside the prepared recipe, and retains a selection log there. It does not
write the unused question pool. Pinned source revision, shard names and selection seed are recorded in the split
manifest. The CPU environment needs the `datasets` package (including its parquet support), as the original
`prep_eli5.py` did; install it in the personal venv if the Cook module does not supply it.

Optional reuse: add `--eval-heldout data/eli5/eval_heldout.jsonl` for an existing local file, or
`--eval-repo OWNER/DATASET --eval-revision EXACT_COMMIT_OR_EXPLICIT_BRANCH --eval-filename eval_heldout.jsonl`
for an existing HF file. A real evaluation reference already in the recipe is reused automatically. The template's
`REPLACE_EVAL_COMMIT` triggers automatic creation instead; the final recipe receives actual prepared HF references.
Every route must pass the established checksum and training/validation/evaluation overlap checks before publication.
Explicit missing inputs fail rather than silently switching to different data. On retry, a completed generated file is
reused and checked again. Existing immutable preparation requests still require a new output directory if their settings change.
`--dry-run` prints the CPU job command without downloads, files, or submission.

Wait for the preparation job to finish and `runs/core4/prepared.json` to exist:

```bash
squeue -u "$(id -un)"
# Read the preparation log; interrupted/failed preparation can be retried in a CPU allocation:
# sbatch cluster/tasks.sbatch python study_data.py --request runs/core4/prepared.prepare.json
```

### 2. Load and expand

```bash
HF_HUB_OFFLINE=0 python experiments.py load runs/core4/prepared.json --out runs/core4/spec.json
python experiments.py expand runs/core4/spec.json --validate-inputs
```

This downloads the actual prepared files and model caches. Expansion must print **four** training runs.
To reuse already published prepared inputs, put their exact references into your recipe and start with `load`;
preparation need not be repeated. `make_splits.py` remains available as a direct legacy CLI.

### 3. Submit your four configurations

First obtain a passed smoke proof for your account and the current code:

```bash
python -m cluster.smoke submit --directory runs/cook-smoke --continuation requeue
# Wait for runs/cook-smoke/cook-proof.json to say "passed" before submitting experiments.
```

For **one GPU**, omit `--parallel`: one worker trains and evaluates all four configurations sequentially.
For **four independent one-GPU jobs**, use:

```bash
python experiments.py submit runs/core4/spec.json \
  --runs-root runs/core4/students \
  --parallel --max-active-jobs 4 \
  --cook-proof runs/cook-smoke/cook-proof.json --dry-run
# Inspect, then repeat without --dry-run to submit.
python experiments.py status runs/core4/spec.json --runs-root runs/core4/students --slurm
```

Each worker independently checkpoints and uses the smoke-tested continuation when its early time warning arrives.
Slurm chooses GPU/node placement; pending jobs count toward `--max-active-jobs`. Check actual account limits first.
The generic shard flags remain for backward compatibility, but this workflow needs no manual assignment numbers.

### 4. Per-configuration HF publication and interruption recovery

After **training and all requested evaluations for one configuration** finish, its worker attempts publication immediately.
It uploads the final LoRA adapter, evaluated snapshots, training metrics, training config/DONE, complete answers,
evaluation summaries/index, and available `ckpt.pt`, `ckpt_prev.pt`, `checkpoint_info.json` recovery artifacts.
Large recovery files are streamed. Workers' Slurm logs, caches, lock files and unfinished artifacts are excluded.
Local artifacts remain on Cook.

```text
cs684-team09/eli5-kgw-dp-students-360m-n10k-e2-s0 (private HF model repo)
├── students/
│   ├── <configuration-run-id>/
│   │   ├── config.json, DONE, training_metrics.jsonl
│   │   ├── ckpt.pt, ckpt_prev.pt, checkpoint_info.json
│   │   ├── adapter/
│   │   ├── snapshots/epoch-1/
│   │   ├── evaluations/                 # portable complete answers and summaries, including base
│   │   ├── evaluation_index.json
│   │   ├── README.md
│   │   └── publication.json            # atomic completion manifest with file hashes
│   └── <other-configuration-run-id>/
└── aggregates/<aggregation-id>/         # added only by the explicit aggregate --publish step
    ├── summary.csv
    └── aggregation.json
```

Teammates commit disjoint configuration folders. Optimistic parent-commit conflicts are retried a bounded number of times.
HF exposes the artifacts and `publication.json` together in a commit. If a job is stopped during transfer,
no successful local receipt is written; retrying checks the remote manifest first. If the commit succeeded but the
process died before saving its receipt, retry restores the receipt without uploading unchanged artifacts again.
The local receipt is `upload_receipt.json`; status can report `upload_pending` with an exact retry command.

A normal time-warning continuation retries the upload when the worker resumes. Network failures do not trigger
unlimited GPU retries. If an allocation spends its time only uploading without durable progress, it stops with
`upload_pending`; retry the indicated command in a CPU allocation (no retraining):

```bash
sbatch cluster/tasks.sbatch python upload.py runs/core4/students/ACTUAL_RUN_ID \
  --repo cs684-team09/eli5-kgw-dp-students-360m-n10k-e2-s0 --configuration
```

This retry also works after a hard kill or manual cancellation. Inspect `sacct`/logs after an abrupt kill;
a stale running/interrupted status is not proof that publication succeeded. `publication.json` and a local receipt
record successful publication. Other workers continue independently. Private destinations require write access
for all teammates. Cook GPU memory and four-worker performance still require opt-in testing.

### Student watermark detection in reading mode

`core4-grid.json` enables two student detectors. The existing generated-answer KGW detector scores free-running
held-out answers. The open-model detector follows Sections 4.2 and D.2.2 of
[Sander et al. (NeurIPS 2024)](https://proceedings.neurips.cc/paper_files/paper/2024/file/2567c95fd41459a98a73ba893775d22a-Paper-Conference.pdf).
It feeds saved teacher answers through each student checkpoint, scores the model's top next-token prediction
at the first occurrence of each watermark window in its attention prefix, and deduplicates window/prediction
pairs across examples. It uses the inclusive binomial tail from the authors' released KGW detector,
with its numerical floor of 1e-200 and a detection cutoff of p < 1e-5.

`reading_prompts` sets how many training answers to probe for every model (500 in core4; zero or omitted
disables this method). The same source-order prefix is used for base, snapshots and final models. The repo
uses its original KGW key and one-token window, and separate ELI5 question/answer contexts. The paper used
different models, data and probe sizes. This is the supervised open-model setting, so a positive result measures
signal in familiar contexts. Compare base and wrong-key results, and use matched clean-trained students when
available to assess false alarms. The existing held-out generation results remain the measure of output detection.

The evaluator checkpoints reading-mode progress and shares the base-model result across workers with identical
probes. Published `evaluation_index.json` entries carry the reading-mode report; aggregation puts both detectors
in `summary.csv` under `detector_method`. Reading-mode rows report full-pool and per-budget counts, green fraction,
p-value and log10 p-value. Budgets beyond the available distinct pairs are marked `insufficient_evidence`.
The teacher training-data diagnostic below measures the input signal separately.

To extend a completed run, use its original evaluation plan from `students/workers/<assignment>/manifests/`
and run this in a GPU allocation. Replace the two paths with the actual run directory and plan file:

```bash
HF_HUB_OFFLINE=1 python evaluate.py --train-run <student-run-directory> \
  --manifest <original-evaluation-plan.json> --snapshots all \
  --skip-generation --reading-prompts 500
```

This reuses the completed generations and saved adapters. After completion, republish with the existing
`upload.py --configuration` command and rerun aggregation. For a new core4 submission the worker evaluates both
methods before publication automatically.

### Teacher training-data watermark diagnostic

Future `evaluate.py` runs automatically score the **exact teacher answer token IDs used for student training**,
using their recorded data/config hashes and the student evaluation's keys, filters, budgets, and order-sensitivity settings.
This is CPU scoring, with no new model inference or student training. It reads `train.jsonl` through the training
config's pinned reference; the original `detect.py <generation-directory>` CLI continues to read `generations.jsonl`.

Teacher scoring is shared across student configurations under the same runs root. A blocking file lock lets the
first worker compute the report while concurrent workers wait and reuse it. The cache identity includes the pinned
training/config sources and their content hashes, watermark settings, vocabulary size, evidence budgets, filtering,
order seeds, threshold, and optional clean control. Student epsilon, training seed, and LoRA settings do not affect it.
Thus four students on the same delta/settings require **one** teacher analysis; the 16-student/four-delta matrix
requires **four**. Changed inputs/settings get a new cache entry. Separate runs roots/homes have separate caches;
this is not a cross-account HF coordination service.

The shared local artifact lives at `students/teacher-detection/<analysis-hash>/summary.json`. Only complete summaries
are published atomically; if its owner is interrupted, the lock is released and the next worker can finish the analysis.
An existing compatible per-student report can seed this cache without redetection.

Each student directory still receives a portable copy, `teacher_detection.json`, containing source provenance,
correct-key and wrong-key results, full-pool pooled statistics over all eligible training answers, and exact ordered
evidence-budget curves. These copies identify the same shared report via `analysis_hash`; copying/uploading the
report does not run detection again. Existing HF upload and aggregation layouts remain compatible.
`correct_key_check` describes full-pool detection; `correct_key_budget_check` describes the requested complete budgets.
`insufficient_evidence` is distinguished from a completed budget with no detection. This diagnostic does not block
training or establish student inheritance: weak/absent teacher scores require investigation before interpreting DP effects.

The report is included in both per-configuration and legacy uploads. Remote aggregation downloads/verifies it when
present, and adds `teacher_z`, `teacher_detected`, `teacher_eligible_events`, `teacher_training_sha256`, and
`teacher_detection_status` columns to individual student/base records at matching keys/budgets. It does not count teacher
scores as additional trained models or independent training seeds. Old artifacts remain supported and show
`teacher_detection_status=not_recorded`.

For an already completed run, after updating the Cook clone, submit this **CPU-only** diagnostic for the standard student:

```bash
sbatch --output=runs/eli5-kgw-d2-n10k-e2-s0/teacher-check-%j.out \
  cluster/tasks.sbatch python detect.py \
  --teacher-run runs/eli5-kgw-d2-n10k-e2-s0/students/student-standard-r8-seed0-c2c6d47d7b04 \
  --budgets 1000 5000 10000 50000 \
  --min-answer-tokens 200
```

Optionally add `--teacher-clean-data runs/eli5-kgw-d2-n10k-e2-s0/prepared-data/d0/train.jsonl` to score the
matched clean teacher answers with the same detector. A pinned JSON reference file can be supplied instead.
Clean data must have the same questions in source order and matching teacher/key/gamma/vocabulary metadata.
The clean report is explicitly null when no such control is supplied; it is not an empirical calibration claim.

To attach and publish the report for **all four completed configurations** in one CPU job (scoring once, then
reusing it for the remaining configurations):

```bash
sbatch --output=runs/eli5-kgw-d2-n10k-e2-s0/teacher-backfill-%j.out \
  cluster/tasks.sbatch bash -c '
set -e
for run in "$1"/student-*; do
  python detect.py --teacher-run "$run" --budgets 1000 5000 10000 50000 --min-answer-tokens 200
  python upload.py "$run" --repo cs684-team09/eli5-kgw-dp-students-360m-n10k-e2-s0 --configuration
done
' _ runs/eli5-kgw-d2-n10k-e2-s0/students
```

After this succeeds, rerun the explicit aggregation command to publish a CSV containing the teacher columns.
Existing adapters and generations are reused. Do not resume old frozen GPU workers with changed source code;
this CPU backfill does not need a new Cook smoke proof. Future GPU submissions require a new proof for the updated code.

### 5. Aggregate manually after the required configurations have published

One person submits a CPU-only aggregation job, even when the files were produced under different Cook accounts:

```bash
sbatch --output=runs/core4/aggregate-%j.out cluster/tasks.sbatch \
  python experiments.py aggregate \
  --repo cs684-team09/eli5-kgw-dp-students-360m-n10k-e2-s0 \
  --expected-count 16 --out runs/core4/aggregate --publish
```

Use `--expected-count 4` for a separate repo containing only one teammate's four configurations.
The command resolves `--revision main` once to an exact commit, downloads completed evaluation artifacts
**without checkpoint/adapter weights**, verifies publication hashes, and runs the existing aggregation calculations.
It also downloads full answers needed for strict verification. It refuses the wrong configuration count or invalid/missing
evaluations. For stronger completeness checks, add `--specs` followed by all four teammates' resolved recipe paths;
then the published training identities must match exactly, rather than just the count.

The local `aggregation.json` records the source HF commit, training identities, and CSV digest.
`--publish` uploads the CSV/provenance into `aggregates/<aggregation-id>/` in the same private model repo.
Omit it for local output only. For a laptop, use the same command directly with `--local` (without `sbatch`).
Re-run after interruption; no training is launched by aggregation. Capability evaluation remains unconfigured;
reference NLL and answer diagnostics do not establish retained task capability.

## Load, expand, and run any recipe

After updating the code on Cook, load the existing module/venv and authenticate to HF once:

```bash
module purge
module load llm-r580-llamacpp/2026.10
source ~/venvs/cs684/bin/activate
hf auth login
```

Issue these three commands **on the login node**:

```bash
# 1. Resolve the recipe's HF revisions and download inputs. No corpus processing.
HF_HUB_OFFLINE=0 python experiments.py load experiments/specs/paired.json \
  --out runs/my-study/spec.json

# 2. Preview the configurations. Prepared files need not exist yet.
python experiments.py expand runs/my-study/spec.json

# 3. Submit one worker: prepare data, train, evaluate, and aggregate in its allocation.
python experiments.py submit runs/my-study/spec.json \
  --runs-root runs/my-study/students --continuation none
```

`experiments/specs/paired.json` is an editable example, not a built-in experiment profile. Its JSON currently selects
the team's clean/delta-2 HF teacher datasets, SmolLM2 models, 16 training / 4 validation / 8 evaluation questions,
standard training plus DP epsilon 8, 3, 1, one seed, and one epoch. That expands to eight training configurations.
Changing the datasets, training list, or seeds changes the count automatically. The small settings test the workflow;
they do not establish scientific conclusions. Runtime and queue waiting are not guaranteed.

Use another recipe, edit a copy, or pass repeatable `--set dotted.path=value` overrides to the **load** command. For
example, this creates a different resolved study without changing the template:

```bash
HF_HUB_OFFLINE=0 python experiments.py load experiments/specs/paired.json \
  --out runs/larger-study/spec.json \
  --set preparation.train_size=1000 \
  --set preparation.validation_size=100 \
  --set preparation.evaluation_size=200 \
  --set generation.n_prompts=200 \
  --set training_defaults.epochs=3 \
  --set 'seeds=[0,1,2]' \
  --set 'training=[{"mode":"standard"},{"mode":"dp","epsilon":8},{"mode":"dp","epsilon":3},{"mode":"dp","epsilon":1},{"mode":"dp","epsilon":0.5}]' \
  --set 'detection.budgets=[1000,5000,10000,50000]'
```

Override values accept JSON numbers, booleans, lists, and objects, or bare strings such as `random`. Paths traverse
JSON objects; replace a whole list to change its entries. Override model references with `student.repo_id`,
`student.revision`, `teacher.repo_id`, and `teacher.revision`. Raw HF source references are under
`preparation.sources.clean.data`, `.clean.config`, `.watermarked.data`, and `.watermarked.config`: change both data
and config references together, and declare matching dataset watermark parameters. Sources must contain matching
question IDs. Insufficient eligible pairs cause a preparation error; the pipeline never invents examples or truncates
teacher answers. Larger evidence budgets also require enough generated evidence and may be reported as unreached.

`load --out` resolves explicit branches/tags such as `main` into full commit SHAs and saves an immutable resolved
copy before downloading large files. A receipt beside that copy preserves pins if downloads are interrupted. Repeat
the same command to finish downloads; use a new output path for changed settings. The source recipe is unchanged.
Relative raw local inputs resolve beside the source recipe; relative preparation outputs resolve beside the resolved
recipe. Absolute paths stay absolute. Existing fully pinned recipes can instead use
`python experiments.py load <spec.json>` without `--out`; overrides require `--out`.

The loader downloads dataset files and model caches (excluding ONNX exports), and reads small configuration metadata.
It never parses answer JSONL, filters examples, loads a tokenizer, or instantiates a model. It refuses to run inside a
Slurm allocation. HF repositories must be accessible to your account. The team templates already include the supplied
source metadata digests. Use `load` before submission to cache inputs and save resolved provenance. Custom recipes with existing training files do not require a
`preparation` stage.

Inside the **allocated compute worker**, the reusable `paired_teacher_v1` preparation stage validates source digests,
filters complete teacher answers, checks tokenizer/sequence compatibility, and creates matched, disjoint splits.
`preparation.selection=random` uses seeded sampling by default; `shortest` explicitly selects short pairs and records
that length bias. `preparation.filters` controls minimum/maximum answer tokens, EOS requirements, repetition, and list
formatting. Split sizes and preparation seed are independent JSON settings. Teacher answers and question IDs are
preserved. This preparation operation supports paired clean/watermarked inputs; it is not a general data-transformation
language. Watermark implementations still use the repository's watermark interface.

`teacher.revision=source` optionally requires a consistent teacher revision recorded in the source configurations.
Missing original revisions cause an error with this choice. An explicit revision such as `main` selects a pinned model
for tokenizer checks; it does not reconstruct missing original generation provenance. That limitation remains recorded.
Capability remains `unconfigured` until a substantive scoring protocol is selected and implemented.

Filtering, tokenization, full input validation, content hashing, training, generation, detection, and CSV aggregation run
inside the allocation. Submission only checks package availability and cached file/shard presence. Preparation parameters,
source pins, and code are frozen before submission. The worker atomically saves checksummed preparation outputs, reuses
valid outputs on resume, and records actual input digests in `inputs.json`. Changed or corrupt outputs are refused.
Training configurations and CSV aggregation retain preparation provenance.

`--continuation none` uses a single allocation: if time runs out, inspect status and repeat submission after the old job
exits. Automatic continuation requires the passed opt-in Cook proof described in Phase 4. No job is submitted by `load`
or `expand`. No fully unattended Cook behavior is claimed before those cluster checks pass.

Publication is opt-in: set `output_repo` in the recipe or add
`--set output_repo=YOUR_HF_USERNAME/my-study` when first loading. This uploads the completed experiment to one
private model repo, including recovery checkpoints and the combined CSV. Setting both output fields to `null` keeps results local and the worker
finishes with `compute_complete`. The legacy `output_repo_prefix` selects separate per-run repositories; do not set both. Requested uploads that fail remain `upload_pending`. Input HF datasets are never
modified. The worker writes `summary.csv` beside its work list and prints its path. Monitor with:

```bash
python experiments.py status runs/my-study/spec.json \
  --runs-root runs/my-study/students --slurm
```

The older experiment-specific `--profile` and source/size flags have been replaced by the recipe and generic `--set`
interface. Older resolved preparation manifests using `paired_teacher_fast_v1` must be regenerated into a new output
directory using the current recipe schema; existing frozen work is not silently rewritten.

## Configured team studies

All four recipes contain the actual pinned model/source revisions supplied from the completed Cook pilot.
The inputs are raw `generations.jsonl` and `config.json` in the team's delta0 and delta2 repositories;
no nonexistent HF training/validation/mixture repositories are referenced.

The pilot found **10,642 eligible matched pairs** out of 20,000 answers per source under the existing filters.
The current trial split is **4,000 training / 1,000 clean validation / 1,000 evaluation questions**, leaving
4,642 eligible pairs unused. Core has 8 configurations, mechanisms has 4, and mixtures has 8; paired retains its
small 16/4/8 pilot. The trial keeps two epochs and seed `[0]`, uses training microbatch 2 and LoRA rank 8 / alpha 16
on q/v projections, and preserves the generation and detection configuration. With batch 32, core has 250 steps
per configuration (2,000 total). The earlier ~9-hour projection covers training at the previously observed speed;
the new microbatch/adapter speed and memory use still need a Cook benchmark. Evaluation and queueing add time.
Use this new trial directory and HF destinations rather than changing an existing resolved/frozen study.

The full studies share a recipe-declared preparation stage. Their `output_dir: "../shared-data"` means that resolved
recipes stored in sibling directories share one prepared dataset. For example:

```text
runs/trial-4k/
  core/spec.json
  mechanisms/spec.json
  mixtures/spec.json
  shared-data/
    PREPARED.json
    data_manifest.json
    clean/train.jsonl
    watermarked/train.jsonl
    validation.jsonl
    evaluation.jsonl
    mixtures/wm-0pct/
    mixtures/wm-25pct/
    mixtures/wm-50pct/
    mixtures/wm-100pct/
  students/
```

The first allocated worker filters/tokenizes paired sources and atomically prepares these datasets. The three
full-study recipes use identical split seed, filters, pins, sizes, and declared source watermarks, so subsequent
workers validate and reuse the preparation. Core and mechanisms reuse matching trained models when submitted
with the same `--runs-root`. Standard and DP-epsilon-3 endpoints overlap for seed 0, so those two configurations
need not be retrained after core completes. Each experiment archive includes its assigned configurations, even
when artifacts were reused.

Mixtures use exactly the same 4,000 training question IDs and preserve dataset size. Watermarked example counts
are 0 / 1,000 / 2,000 / 4,000, selected with deterministic nested prefixes. `mix_data.py` builds mixtures inside
preparation; manifests retain actual counts, source digests, exclusions, and row provenance. No separate HF input
publication or manual mixture-building command is needed for these recipes. Custom preparation can set
`mixture_fractions` and explicit `watermarks` for both sources; a study may train on a subset of prepared datasets.
A changed shared configuration is refused rather than overwriting data. Put a changed study under a new common
parent directory.

The trial studies retain the declared epsilon/ablation settings, save an epoch-1 snapshot, and use the final
epoch-2 adapter. Generation batch remains 2. They use up to 512 generated tokens on each of 1,000 evaluation
questions. `generation.intermediate_prompts: 1000` evaluates all 1,000 at intermediate checkpoints too; custom
recipes omitting that setting retain the evaluator's 128-question cap. Evidence budgets are 1K/5K/10K/50K unique
eligible events; available evidence is measured, never guaranteed by question counts alone. Capability scoring
remains unconfigured, and explicit empirical control-collection attachment remains a separate evaluation choice.
Diagnostics and reference loss do not substitute for substantive capability.

Load/preview/run core from the login node after updating code and passing a new Cook smoke test:

```bash
HF_HUB_OFFLINE=0 python experiments.py load experiments/specs/core.json \
  --out runs/trial-4k/core/spec.json
python experiments.py expand runs/trial-4k/core/spec.json
python experiments.py submit runs/trial-4k/core/spec.json \
  --runs-root runs/trial-4k/students \
  --cook-proof runs/cook-smoke-configured/cook-proof.json
```

The proof above must come from a successfully completed opt-in test of this code:
`python -m cluster.smoke submit --directory runs/cook-smoke-configured --continuation requeue`.
Wait for a `passed` proof before submission. After core finishes, repeat load/expand/submit for mechanisms and then
mixtures, using `runs/trial-4k/mechanisms/spec.json` and `runs/trial-4k/mixtures/spec.json`, respectively,
with the same runs root. Do not submit workers concurrently for one person. Outputs target private
`cs684-team09/radioactivity-core-trial-4k`, `radioactivity-mechanisms-trial-4k`, and `radioactivity-mixtures-trial-4k` repositories. Select a
new output repository for a new assignment if one already contains a different frozen experiment.

Repository IDs, filenames, commit SHAs, seeds and hyperparameters can be versioned. They do not grant access to
private data (though public recipes disclose repository names). Tokens, passwords and SSH keys never belong in
recipes. Pin provenance identifies selected tokenizer/model versions; missing original teacher-generation
revision metadata is not reconstructed by choosing those pins. Real full-study runtime, GPU memory, result
quality, and HF write permission still need verification on Cook; local tests use tiny fixtures and mocked uploads.

## One HF repository for a complete experiment

Set the exact destination with `output_repo` (not a prefix). The team recipes target private repositories under
`cs684-team09`: `radioactivity-core-trial-4k`, `radioactivity-mechanisms-trial-4k`, `radioactivity-mixtures-trial-4k`, and
`radioactivity-pilot` (paired recipe). A write-enabled team account is required. Override the destination for a new
frozen assignment; do not reuse a repository already holding a different assignment. For a new experiment:

```bash
HF_HUB_OFFLINE=0 python experiments.py load experiments/specs/paired.json \
  --out runs/my-next-study/spec.json \
  --set output_repo=YOUR_HF_USERNAME/my-next-study
python experiments.py expand runs/my-next-study/spec.json
python experiments.py submit runs/my-next-study/spec.json \
  --runs-root runs/my-next-study/students \
  --cook-proof runs/cook-smoke-requeue/cook-proof.json
```

This mode requires the complete, unsharded recipe: omit `--seed`, `--run-id`, and sharding flags. The worker trains
sequentially, evaluates every requested target, aggregates `summary.csv`, then starts a separate online uploader.
No per-configuration repositories are created. Use a new HF repository for each frozen experiment assignment.
The legacy per-run upload mode remains available through `output_repo_prefix` and supports the existing sharding workflow.

The private model repository has this layout (its root corresponds to your local `students/` directory):

```text
YOUR_HF_USERNAME/my-next-study/
  README.md
  experiment_manifest.json          assignment identity and SHA256 file manifest
  summary.csv                       combined results
  <run-id>/
    README.md
    config.json
    DONE
    ckpt.pt                         latest recovery checkpoint, if present
    ckpt_prev.pt                    previous recovery checkpoint, if present
    checkpoint_info.json
    training_metrics.jsonl
    adapter/                        final LoRA adapter
    snapshots/epoch-1/              requested and evaluated snapshots
    snapshots/epoch-2/
    evaluation_index.json           portable relative collection/summary pointers
    evaluations/                    complete trained-student collections and analyses
  base-evaluations/                  shared base collections and analyses, stored once
  workers/<assignment-hash>/
    worklist.json
    status.json                     normalized compute-completion snapshot
    inputs.json
    submission.json
    continuations.json
    manifests/
    slurm-<job-id>.out
    summary.csv
```

Only existing allowed artifacts are included; empty/unrequested snapshot directories are not invented. Lock files,
temporary files, unrelated run directories, arbitrary extra files, and upload receipts are excluded. Model/tokenizer
caches and prepared source datasets are not copied; pinned references remain in configurations and frozen plans.
Recovery checkpoints contain adapter, optimizer, scheduler, RNG, data-position and DP-accountant state, not a full
base-model copy. Resuming from an archive also requires the matching code and input caches. Load a final adapter
using its pinned base model and `subfolder="<run-id>/adapter"`. Evaluation indexes are portable; recorded absolute
source paths in provenance/configurations remain historical references.

The uploader requires complete training, every requested evaluation protocol, a worker completion record, and a CSV
without missing/failed records. `insufficient_evidence` is a valid measurement and does not by itself block publication.
It locks all writers and creates a temporary disk snapshot before publishing a single commit. Allow extra disk space
for that snapshot. Large recovery files are streamed/copied as files rather than accumulated in Python memory.
The manifest makes file-integrity verification possible without unpickling checkpoints. Live Slurm logs are captured
at upload time; final upload/shutdown log lines remain on Cook.

For your **already completed experiment**, no retraining or recipe change is needed. Run on the Cook login node:

```bash
# Validate and list files without any HF request.
python upload.py runs/my-study/students --experiment \
  --repo YOUR_HF_USERNAME/my-study --dry-run

# Publish one private experiment repo, including both available recovery checkpoints.
HF_HUB_OFFLINE=0 python upload.py runs/my-study/students --experiment \
  --repo YOUR_HF_USERNAME/my-study
```

If more than one work list exists, explicitly add
`--work-list runs/my-study/students/workers/<assignment-hash>/worklist.json` to select the complete assignment.
Completed old work lists can be archived after updating code; their hashes, owner, and scientific identities are still
validated. Frozen work lists are never rewritten. The new publication feature changes code fingerprints, so a **new
Cook smoke proof is required before submitting future jobs**; do not replace source files while old jobs are active.

Successful publication stores `workers/<assignment-hash>/experiment_upload_receipt.json` locally with the HF commit
and marks the worker `fully_complete`. Repeating an unchanged upload checks the remote head and skips an unnecessary
commit. Public destinations and destinations belonging to a different assignment are refused. With automatic publication,
a network failure or upload-time warning leaves `upload_pending` with the exact retry command; retry on the login node
without training or another GPU allocation. This feature has local/mocked HF coverage; a real Cook upload still needs
verification with your write-enabled account.

## Phase 1: experiment recipes and pinned inputs

`experiments.py` expands JSON recipes into individual saved configurations. It does not submit Cook jobs or run a
whole recipe. Phase 2 adds individual training with mechanisms/snapshots/validation and `mix_data.py`; Phase 3 adds
evaluation, evidence curves, aggregation, and completed-artifact uploads. Phase 4 adds frozen assignments and one
sequential Cook worker per person. Actual Cook continuation/connectivity still require the opt-in smoke below.

Preview the examples without ML packages, network access, or GPU allocation:

```bash
python experiments.py expand experiments/specs/core.json
python experiments.py expand experiments/specs/core.json --seed 0
python experiments.py expand experiments/specs/mechanisms.json
python experiments.py expand experiments/specs/mixtures.json
```

The current core recipe expands to **8** runs: two datasets × four training settings × one seed. Counts are
computed from the lists: adding a fourth DP epsilon alongside standard training gives **10** runs; restoring three
seeds gives 24 runs for the original four training settings. Select a single
configuration with `--run-id <printed-id>` when previewing. Configured mechanism and mixture recipes prepare inputs
from the same pinned raw sources as core. The standalone `mix_data.py` CLI remains available for custom datasets.

Each recipe contains `student` and `teacher` model references, a `datasets` list with pinned input files and watermark
metadata, a `training` list, `seeds`, and `generation` settings. `training_defaults`, `detection`, `validation`,
`snapshot_epochs`, `output_repo`, `output_repo_prefix`, and an explicit `preparation` stage are optional. Unknown fields are rejected to catch misspellings. Model,
prompt, decoding, and training defaults are resolved explicitly into each saved configuration.

The team recipes contain real model/source commit SHAs and declare future prepared inputs. Custom templates can
preview visibly unresolved `REPLACE_*` revisions, but validation and saving refuse them. Use explicit pins or let
`load --out` resolve an explicitly selected branch/tag. Validation examples:

```bash
python experiments.py expand experiments/specs/core.json --validate-inputs
python experiments.py expand experiments/specs/core.json --write-manifests runs/manifests
```

`--validate-inputs` checks reference syntax and pins, not remote existence or access, and does not download anything.
For local recipe fixtures, use `{"path": "relative/train.jsonl"}`; relative paths resolve beside the recipe. Local
file contents are hashed. CLI reference files follow the same rule. Duplicate question IDs and invalid JSONL rows
are errors rather than silently discarded examples.

Saved configurations use this layout:

```text
runs/manifests/<run-id>/training.json
runs/manifests/<run-id>/plans/<plan-hash>.json
```

The immutable training record stores a full training hash. Each complete plan separately includes its generation
and detection hashes, validation reference, requested snapshots, output destination, and Git provenance. Changing
only detector budgets reuses both the training and generation identities. Changing generation sampling creates
new generation/detection identities while retaining the model identity. Snapshot schedules, recipe names/labels,
validation evaluation settings, and output destinations do not change training identity. Equivalent training
configurations in different recipes have the same run ID. Changed preferences produce another immutable plan.

Git commit and dirty status are recorded separately from these parameter hashes. Existing direct scripts permit a
code change on restart and record the current commit; they do not promise identical behavior across code changes.
Keep the same code commit for a scientific run. Phase 2 accepts an individual saved configuration with
`student.train --manifest <plan.json>`; `experiments.py submit` executes frozen assigned plans through Phase 4.

### HF references and direct CLIs

All three input consumers accept a reference JSON file, for example `questions-ref.json`:

```json
{
  "repo_id": "cs684-team09/REPLACE_QUESTION_DATA_REPO",
  "revision": "REPLACE_WITH_FULL_COMMIT_SHA",
  "filename": "eval_heldout.jsonl"
}
```

Replace the placeholders before use. For student training, point to filtered `train.jsonl`; `config.json` is loaded
from the **same pinned dataset commit** (`--data-config-filename` can select another metadata file). HF metadata
filenames are relative to the repository root; local metadata filenames are relative to the training file's parent.

```bash
python -m teacher.generate --run-dir runs/teacher-d2 --prompts pool-ref.json --delta 2
python -m student.train --run-dir runs/student-d2 --data training-ref.json --mode dp --epsilon 3 \
  --validation validation-ref.json --eval-prompts questions-ref.json
python -m student.generate --train-run runs/student-d2 --prompts questions-ref.json
```

Local JSONL files and local teacher directories still work. A bare HF repository now needs its exact revision:

```bash
python -m student.train --run-dir runs/student-d2 \
  --data cs684-team09/eli5-1.7b-kgw-delta2 --data-revision "$DATA_COMMIT" --mode dp --epsilon 3 \
  --validation validation-ref.json --eval-prompts questions-ref.json
python -m teacher.generate --run-dir runs/teacher-d2 --delta 2 \
  --prompts "$QUESTIONS_REPO" --prompts-revision "$QUESTIONS_COMMIT" --prompts-filename pool.jsonl
```

For fully pinned model loading, teacher generation accepts `--model-revision` and `--student-revision` (tokenizer
check). Student training accepts `--model-revision` and `--teacher-model-revision`. Student evaluation reuses the
model revision recorded by training. Existing model defaults remain usable; where available, the resolved model
commit is recorded. Pin both model revisions explicitly for the actual experiments.

Prepare each user's HF cache **once on the Cook login node**, using actual SHAs:

```bash
hf download HuggingFaceTB/SmolLM2-360M-Instruct --revision "$STUDENT_COMMIT"
hf download HuggingFaceTB/SmolLM2-1.7B-Instruct --revision "$TEACHER_COMMIT" --exclude "onnx/*"
hf download "$QUESTIONS_REPO" --repo-type dataset --revision "$QUESTIONS_COMMIT"
hf download cs684-team09/eli5-1.7b-kgw-delta2 --repo-type dataset --revision "$DATA_COMMIT"
```

The helper passes the exact revision to `hf_hub_download` and uses offline cache-only loading when
`HF_HUB_OFFLINE=1`. An unavailable revision fails rather than switching to another commit. See the
[HF download API](https://huggingface.co/docs/huggingface_hub/package_reference/file_download) for cache/revision
semantics. Each run also records input content digests; a later resume refuses changed recorded input contents.
Older run configs adopt the newly added input metadata on their first restart; their previous content cannot be
verified retrospectively.

### Watermark boundary and tests

`watermarks.py` supplies a small name lookup and generation/sequence/pooled detector interface. KGW delegates to
the unchanged `kgw.py` masks, logits processor, and scorer. Teacher generation applies it before temperature/top-p.
The existing `detect.py` table remains KGW-specific; the interface allows another algorithm to return different
statistics later. No additional watermark algorithm is implemented in Phase 1.

Run the focused offline tests with the normal project environment (torch, Transformers, PEFT, and HF Hub installed):

```bash
python -m unittest discover -s tests -v
```

Recipe/identity/basic data tests also work without ML dependencies; dependency-specific tests are explicitly skipped
when packages are missing. No test downloads model weights or reads private HF repositories.

## Phase 2: training, snapshots, and matched mixtures

All training uses **AdamW**, with a configurable gradient mechanism:

| Mode | Per-example clipping | Gaussian noise | Accounted privacy epsilon |
|---|---|---|---|
| `standard` | No | No | None |
| `clip_only` | Yes | No | None: non-private ablation |
| `noise_only` | No | Yes, matched to a full-DP reference | None: non-private ablation |
| `dp` | Yes | Yes | Opacus RDP accountant |

For `dp`, set `--epsilon`; for ablations, set `--matched-epsilon` to the full-DP target being compared. The reference
uses the same training size, sample rate, duration, `--dp-delta`, and `--max-grad-norm`. The Gaussian standard deviation
on the summed gradient is `reference_noise_multiplier * max_grad_norm`. All modes divide the accumulated sum by the
**expected** batch size, not the sampled batch size; noise is added once per logical batch, after microbatch accumulation.
Clipping uses a single per-example norm over all trainable adapter parameters. Numerical tests compare this update
with Opacus's clipped optimizer.

`--max-grad-norm` now controls per-example clipping and the reference noise scale. Standard training defaults to no
clipping. To reproduce the old non-private batch-clipping behavior, explicitly pass `--global-max-grad-norm 1`.
Global clipping is standard-only so it does not obscure the clipping/noise ablations. `--dp` remains a deprecated
alias for `--mode dp`; conflicting mode flags are rejected. Phase 1/older recovery checkpoints cannot safely resume
under these changed mechanisms: use a new run directory. Existing adapters remain usable for generation.

Opacus supplies per-example gradients in clipped modes and calibrates/accountants the full-private mode. If a
trainable parameter has missing or malformed per-example gradients, training fails rather than dropping it.
An empty Poisson batch still executes AdamW with a zero sum plus the configured noise; full DP accounts for that
logical step. Noise uses its own saved Torch generator, separate from dropout and deterministic batch selection.

Install extras in the Cook venv without reinstalling the cluster's torch:

```bash
pip install --no-deps opacus opt_einsum scipy
```

### Clean validation and held-out separation

New training runs require both `--validation` and `--eval-prompts`, accepting local JSONL or pinned reference JSON.
Validation rows require `question_id`, `question`, and a nonempty clean `answer`. Saved `token_ids` may be supplied;
otherwise reference answer text is tokenized. Training always uses the teacher's saved token IDs.
`--eval-prompts` is read only to check split separation; this phase does not generate evaluation answers.

Training, validation, and evaluation must be disjoint by ID and normalized question text. The current `prep_eli5.py`
does not supply clean validation answers; paired preparation creates them from held-out clean teacher answers.
Direct CLIs can instead use independently prepared references. Validation is answer-token-weighted NLL,
excluding prompt and padding loss and including the EOS target for complete answers. Long examples cause an error
instead of target truncation. Validation runs under no-grad/eval mode and restores Python, NumPy, CPU/CUDA RNG and
training mode. Validation must be public or otherwise outside the claimed training privacy scope; no early stopping
or schedule adaptation uses its results.

Example single-run commands (replace inputs and model revisions with actual pinned values):

```bash
python -m student.train --run-dir runs/d2-standard --data training-ref.json \
  --mode standard --validation validation-ref.json --eval-prompts questions-ref.json \
  --snapshot-epochs 1 2 --model-revision "$STUDENT_COMMIT" --teacher-model-revision "$TEACHER_COMMIT"

python -m student.train --run-dir runs/d2-eps3 --data training-ref.json \
  --mode dp --epsilon 3 --validation validation-ref.json --eval-prompts questions-ref.json \
  --snapshot-epochs 1 2 --model-revision "$STUDENT_COMMIT" --teacher-model-revision "$TEACHER_COMMIT"

python -m student.train --run-dir runs/d2-clip --data training-ref.json \
  --mode clip_only --matched-epsilon 3 --validation validation-ref.json --eval-prompts questions-ref.json

python -m student.train --run-dir runs/d2-noise --data training-ref.json \
  --mode noise_only --matched-epsilon 3 --validation validation-ref.json --eval-prompts questions-ref.json
```

An individual complete Phase 1 plan already carries validation, evaluation prompts, and snapshot choices:

```bash
python -m student.train --run-dir runs/my-run --manifest runs/manifests/<run-id>/plans/<plan-hash>.json
```

Scientific CLI overrides of a manifest are rejected. A `training.json` record can also be passed, but then supply
validation/evaluation inputs explicitly. The original recipe hash is retained as `training_hash`; an additional
`execution_hash` covers actual input/teacher content, model identity, and implemented mechanism settings. Direct
CLI runs derive both from the actual training setup. Validation/snapshot/logging choices do not alter training identity.
Changing the in-training validation source during resume is refused to keep snapshot metrics interpretable.

### Recovery and snapshots

```text
runs/<run>/
  config.json
  ckpt.pt                     atomic rotating recovery checkpoint
  ckpt_prev.pt                previous recovery checkpoint
  training_metrics.jsonl
  snapshots/epoch-1/           adapter + metadata.json
  snapshots/epoch-2/
  adapter/                    final adapter + metadata.json
  DONE
```

Recovery saves adapter, AdamW/scheduler state, step, RNGs including the noise generator, pinned sources, training
identity, and the RDP accountant. A corrupt latest checkpoint falls back to the previous valid one; mismatched
training identity is an error. Metrics beyond the recovered step and partial trailing metrics rows are discarded
before deterministic replay. SIGTERM saves at a safe boundary. `--stop-after-step N` checkpoints and exits early for
local smoke tests; remove that option to finish the same run. This does not change the calibrated total duration.

Use `--snapshot-epochs` and/or `--snapshot-steps`. Requested epochs are expected Poisson passes (`step * batch_size / N`),
not exact visits to each example. Snapshots contain independently loadable LoRA adapters and checksummed metadata,
not optimizer state. They are committed by directory rename and cannot overwrite different weights. Adding a past
snapshot after resuming beyond its step is refused. Final models are always validated and saved.

The noise multiplier is fixed for the full planned duration. Metadata records actual cumulative epsilon at each
milestone and the final achieved epsilon (calibration tolerance 0.01); ablations have no actual epsilon. Adding
validation or snapshots does not change the optimization RNG trajectory. The accounting is for randomized
example-level Poisson Gaussian adapter training under its assumptions; filtering/mixture construction, raw training
losses, and validation metrics are not privatized. This reproducible research code uses seeded, non-cryptographic
randomness and is not a production privacy deployment. Do not treat publishing its raw metrics or random seeds as
an independently protected DP release.

### Build watermarked-fraction datasets

Use matched clean (`delta=0`) and watermarked teacher directories or pinned references. The builder loads tokenizers
only, compares vocabularies/rendered prompts, checks token IDs, and writes a tokenizer fingerprint. It excludes
validation/evaluation questions by ID/text, then selects one fixed-size paired question set. Nested prefixes of the
same shuffled set receive watermarked answers, with explicit nearest-integer, half-up rounding.

```bash
python mix_data.py --clean clean-ref.json --watermarked watermarked-ref.json \
  --size 10000 --fractions 0 0.25 0.5 1 --seed 42 \
  --validation validation-ref.json --eval-prompts questions-ref.json --out-dir runs/mixtures
```

Each `wm-0pct`, `wm-25pct`, `wm-50pct`, and `wm-100pct` directory has `train.jsonl`, `config.json`,
`mixture_manifest.json`, and `DONE`. Rows retain source label, original row index, and row digest; the manifest
resolves labels to exact source revisions/content digests, selected-question identity, exclusions, and actual counts.
All fractions have the same question IDs/order/total size. Existing output is checked and never silently replaced.
The config describes the target watermark for detection, including for the 0% control.

The existing uploader accepts these train-only mixture directories as private HF datasets:

```bash
python upload.py runs/mixtures/wm-25pct --repo cs684-team09/<chosen-mixture-repo>
```

This command publishes only when explicitly run. Put the resulting actual HF commit in `mixtures.json`, or use the
local `train.jsonl` in development. Recipe expansion does not build or publish mixtures automatically.

The Phase 2 test suite creates its own tiny Llama/tokenizer locally and runs all four modes, snapshot reloads,
interruption/recovery, and mixture construction on CPU. No pretrained model downloads are needed:

```bash
python -m unittest discover -s tests -p test_phase2.py -v
```

## Phase 3: evaluate saved models and reuse answers

Run evaluation on an allocated compute node, or locally for small fixtures. No command here submits jobs.
Training must have recorded a pinned base-model revision (or a local model with content digests), clean validation
references, and disjoint evaluation questions. These are reused by default; `--prompts` and `--validation` accept
the same pinned-reference JSON files or local paths as training. Prepare remote inputs in the offline cache first.

```bash
# Base + final. Sampling batch 8 is illustrative; choose a size that fits the allocated GPU.
python evaluate.py --train-run runs/student-d2 --batch-size 8

# Selected intermediate checkpoints; keep their evaluation small by default (128 questions).
python evaluate.py --train-run runs/student-d2 --snapshots epoch-1 final \
  --intermediate-prompts 128 --batch-size 8
# --snapshots all selects every completed snapshot plus the final adapter.

# Change only detection settings: no generation or training; NLL is reused.
python evaluate.py --train-run runs/student-d2 --batch-size 8 --skip-generation \
  --budgets 1000 5000 10000 50000 --wrong-keys 42 43 --order-seeds 0 1 2 3 4

# Use completed original-base / clean-distilled collections as negative controls.
# Supply generation directories printed by earlier evaluate.py invocations, not training directories.
python evaluate.py --train-run runs/student-d2 --batch-size 8 --skip-generation \
  --clean-control "$BASE_GENERATION_DIR" "$CLEAN_GENERATION_DIR"

# Optional: use one complete saved Phase 1 plan for generation/detection defaults.
python evaluate.py --train-run runs/student-d2 --manifest "$PLAN_JSON" --batch-size 8
```

Generation settings must match when reusing collections, including batch size, temperature, top-p, token limit,
generation seed, pinned prompts, and checkpoint bytes. New settings get a new generation directory; detector keys,
thresholds, and budgets get a new analysis directory under the same collection. Models are never retrained here.
`--n-prompts N` collects/evaluates a question prefix. Increasing N on the **same fixed question pool** extends the
collection without deleting DONE or changing saved rows. Re-running the same command resumes complete question
IDs and repairs a torn final JSONL line. Changing the question pool instead creates a separate collection.
Stable full-pool batch boundaries can compute up to batch-size minus one extra answers at the prefix boundary;
only requested answers are retained. Reported raw-token counts measure retained responses, not hardware FLOPs.

Base answers are shared under `runs/base-evaluations/<generation-hash>/` by default (or `--base-dir`). They have
no training seed. Student outputs live in `<train-run>/evaluations/<snapshot>/<generation-hash>/`; each analysis
has one `analyses/<evaluation-hash>/summary.json`. `evaluation_index.json` explicitly references the collections
and summaries, including the shared base. Do not move shared base directories independently of that index.

Evidence budgets count **globally unique, within-answer adjacent response-token pairs**, in source question order
and response-token order. Prompt-to-answer transitions never count. Default budgets are 1K/5K/10K/50K; filters
default to at least 16 unique pairs and 200 answer tokens. Reports distinguish eligible pairs, raw tokens consumed
by the detector, full retained tokens collected through the last answer, and partial last-answer consumption.
Answers stay intact for utility. Unavailable budgets are marked `insufficient_evidence`; answers are never repeated
to fill a budget. Extend collection or supply a larger disjoint question pool for more evidence.

Thresholds are fixed before reporting (default z > 4), with approximate one-sided KGW p-values, correct/wrong keys,
and empirical false-positive fractions over supplied compatible clean/base collections. Control collections must
share the base model/tokenizer, prompt source, and sampling setup; repeated paths do not inflate control counts.
Publish each clean control's training run separately to retain its complete raw control collection on HF.
No automatic threshold fitting is implemented. Any future fitting requires a separate calibration split.
Question-order permutations recompute global deduplication and report descriptive mean/SD/range separately from
training-seed variation. Nested budgets, wrong keys, and orderings are correlated measurements, not new independent
replicates. No ordinary pair bootstrap or confidence interval is claimed.

Utility uses full answers for token length, EOS/truncation, and repetition diagnostics. Clean-reference NLL is
token-weighted, answer-only (including EOS), with training's sequence-length limit; matching snapshot NLL is reused.
**No substantive capability benchmark/scoring protocol has been chosen.** Summaries explicitly say `unconfigured`.
These diagnostics do not establish retained task performance; Experiment 1's scientific utility gate remains unmet.
Select and pin a capability task, dataset split/revision, and scoring protocol before scientific rollout.

```bash
# One CSV: individual results, training-seed mean/sample SD, missing/failed records.
python aggregate.py runs/student-d2-seed0 runs/student-d2-seed1 --out summary.csv
# Also report expected-but-missing runs from a fully pinned recipe.
python aggregate.py experiments/specs/core.json --runs-root runs --out summary.csv

# Inspect private HF publication without network access.
python upload.py runs/student-d2 --repo "$RESULTS_REPO" --dry-run
# Explicit publication, only when intended (normally on the login node with internet).
python upload.py runs/student-d2 --repo "$RESULTS_REPO"

# Focused offline smoke: creates/trains a tiny local model and evaluates all target types.
python -m unittest discover -s tests -p test_phase3.py -v
```

Aggregation deduplicates reused physical models within the same evaluation protocol and separates question-order
sensitivity from training seeds. One seed has no estimated seed SD. Duplicate seed artifacts are flagged instead
of counted as independent runs. Rows retain actual/target epsilon, detector settings, pinned source metadata,
and HF commit references when that evaluation appears in an upload receipt. Missing input recipes are not invented.

Uploads freeze writers with existing advisory locks, validate completed adapter/answer/summary artifacts, and use
an explicit allowlist: final adapter, evaluated snapshots, referenced complete generations and summaries, configs,
evaluation index, training metrics, and a model card. In single-run mode, rolling optimizer/accountant checkpoints, lock files, temporary
files, and incomplete collections are excluded or rejected. Complete-experiment mode below explicitly includes recovery checkpoints. Shared base artifacts are copied under a portable
published index. Uploads default private and refuse an existing public destination without explicit `--public`.
`upload_receipt.json` records the commit and content fingerprint; unchanged uploads are skipped if the remote head
still matches. Legacy teacher `--partial` uploads remain supported and are labeled partial. Legacy student generation
folders remain readable by direct `detect.py`; Phase 3 requires a new collection with verified identities and JSON DONE.
Use `evaluate.py` to index student collections for publication. `--upload --repo ...` on evaluate.py explicitly invokes
the same uploader after evaluation; no evaluation command publishes by default.

## Phase 4: one sequential Cook worker per person

`experiments.py submit` sorts unique training configurations and assigns sorted position modulo teammate count.
The current core matrix has 8 configurations: legacy four-way sharding would assign two each. Matrix sizes remain dynamic; assignments
balance counts, not GPU hours. A worker requests **one node, one GPU, and one task**, and finishes its assigned runs
sequentially. Four teammates therefore run up to four students concurrently. No array or multi-GPU worker is used.
Other manually submitted jobs still count toward your cluster allowance; inspect `squeue -u "$USER"` first.

```bash
# The default one-experiment-repo mode uses a complete unsharded recipe.
python experiments.py submit runs/trial-4k/core/spec.json --runs-root runs/trial-4k/students --dry-run
# Legacy sharding/filtering requires selecting per-run publication in a separate resolved recipe.
HF_HUB_OFFLINE=0 python experiments.py load experiments/specs/core.json \
  --out runs/sharded-study/core/spec.json \
  --set output_repo=null --set output_repo_prefix=cs684-team09/student-sharded
python experiments.py submit runs/sharded-study/core/spec.json --runs-root runs/sharded-study/students \
  --shard-index 1 --num-shards 4 --dry-run
```

Before submission, load the resolved inputs, verify datasets/control definitions, and check batch/microbatch sizes
fit the GPU. Team pins are filled from supplied pilot metadata; custom recipes with `REPLACE_*` still cannot execute. The substantive capability
protocol remains unconfigured; workflow completion does not mean the scientific utility gate has been met.

On Cook's login node, load the existing environment and cache exact inputs once, under persistent home storage:

```bash
module purge
module load llm-r580-llamacpp/2026.10
source ~/venvs/cs684/bin/activate
# Use hf download --revision <full SHA> for both models and every dataset reference, as above.
# Download each teacher dataset's config.json at the same revision as train.jsonl.
# Exclude the teacher's onnx/* files. Never install a replacement torch into this environment.
python experiments.py submit experiments/specs/core.json --seed 0 --dry-run --check-caches
```

Login-node checks use local cache lookups and file/shard presence checks, without parsing datasets or loading
tokenizers/model weights. The allocated worker checks disjoint splits, watermark/source metadata, and full input
content digests. Actual submission also checks Slurm, persistent home paths, writability, and
at least 1 GiB filesystem free space. Check your **home quota and expected checkpoint space** separately; filesystem
free space does not measure your personal quota. Missing caches fail instead of downloading inside jobs.

Automatic continuation is **gated by a real Cook smoke receipt**, tied to account, cluster, and current source files.
Local tests mock Slurm and cannot establish Cook policy. Run the short opt-in test yourself only when ready:

```bash
# Preview first. This command does not submit anything.
python -m cluster.smoke submit --directory runs/cook-smoke-requeue --continuation requeue --dry-run
# Opt-in: submits a tiny one-GPU, five-minute allocation, then requeues the same worker once.
python -m cluster.smoke submit --directory runs/cook-smoke-requeue --continuation requeue
# To also test private compute-node publication, explicitly add:
#   --hf-smoke-repo "$PRIVATE_SCRATCH_REPO"

# If requeue is rejected, inspect its logs, ensure no active worker remains, and test the fallback separately:
python -m cluster.smoke submit --directory runs/cook-smoke-dependent --continuation dependent
```

The first smoke allocation waits at one tiny DP optimizer step for the **real** Slurm warning (short-test warning
120 seconds; production warning 600 seconds). It forwards TERM to the trainer, waits for its checkpoint and exit,
then requests continuation. The successor checks job/restart identity, resumes the checkpoint, compares four-step
training/accountant/RNG state with an uninterrupted reference, and evaluates tiny saved adapters. A dependent
successor additionally checks that the predecessor has left the queue. HF connectivity/auth is probed in an online
subprocess. A second local process also verifies that the persistent worker lock rejects duplicate writers. The HF
probe performs an actual tiny private upload only when a scratch repo is explicitly supplied. Test outputs
stay in home storage. A passed continuation/resume test writes `<smoke-directory>/cook-proof.json`; HF may still
be reported unavailable or upload unverified. Requeue policy, nested sbatch permission, GPU behavior, and HF access
are **unverified until this test succeeds on Cook**. Each test uses at most two short allocations, without real models.

```bash
# After the smoke passes, use its printed proof path. --continuation auto adopts its tested mode.
python experiments.py submit runs/trial-4k/core/spec.json --runs-root runs/trial-4k/students \
  --cook-proof runs/cook-smoke-requeue/cook-proof.json

# A deliberate single-allocation pilot can run without a continuation proof:
python experiments.py submit runs/trial-4k/core/spec.json --runs-root runs/trial-4k/students --continuation none

python experiments.py status experiments/specs/core.json
python experiments.py status experiments/specs/core.json --slurm
squeue -u "$USER"
```

After Slurm reports an accepted job ID, the worker lives on Cook and the laptop may be closed. With continuation
`none`, it stops at the warning and needs an explicit resume. Submission freezes full plans, pinned source/preparation
identities, source-code hashes, and round-robin assignments in `runs/workers/<assignment-hash>/worklist.json`. The
allocated worker freezes actual input digests in `inputs.json` after preparation/validation. Recipe edits never
change that list. Manifests/status/logs/continuation receipts stay beside it; training recovery remains in each
stable `runs/<run-id>/` directory. Do not edit a frozen list, overwrite active run directories, or change submitted
source files while jobs are active. A deliberate changed configuration can use a new `--wave NAME` after prior
workers stop. Different recipes can share validated training artifacts; generation/detection identities remain separate.

`pipeline.py` validates DONE/adapter/snapshot metadata, sealed answer collections, matching evaluation summaries,
and content-matched private upload receipts. Valid completed stages are skipped. `status.json` records current
operation, last error, and per-run `compute_complete`, `fully_complete`, `upload_pending`, or `failed` states;
brief status commands report the recorded worker state without revalidating corpora on the login node. An informational `checkpoint_info.json`
tracks progress; only the real optimizer/accountant checkpoint is used to resume training.

The worker preserves fp32, the Cook module/venv, `--exclude=cook033,cook034`, and allocator guidance. Cook034 is
excluded after a device-handle error and CUDA initialization failures in diagnostic job 2895; an idle Slurm state
does not establish GPU health. Remove that exclusion only after repair and a successful GPU check. It refuses silent CPU
fallback and never modifies GPU visibility. At the warning, it stops the child and waits for exit/lock release
before `scontrol requeue` or **one** `sbatch --dependency=afterany:<current-job>` continuation. A persisted request
prevents duplicate successors. An ambiguous lost sbatch response stops automatic retries: inspect `squeue`/`sacct`
and reconcile the receipt before resubmitting. Dependent jobs cannot run until the predecessor terminates, per
[Slurm dependency semantics](https://slurm.schedmd.com/sbatch.html). Unexpected OOM/configuration/stage failures
are recorded and other independent runs continue; failed runs require explicit `--retry-failed` on submission.
A checkpoint grace timeout or repeated allocation without durable progress stops continuation. `scancel`/TERM
requests safe exit **without** scheduling another worker. Hard kills or node failures may need explicit resubmission.

Submission refuses any existing active/pending Slurm jobs for the same person, including legacy/manual jobs,
to avoid allocating a second node. Assignment/run locks also prevent simultaneous writers. The dependency fallback
may have one **pending** successor while its predecessor
exits; it never requests a concurrent second allocation. These checks do not cancel or alter unrelated jobs.

HF uploads run in separate online processes after computation. Failures preserve all local artifacts and print
pending upload commands; no GPU chain is kept alive solely to retry uploads. When publication was requested, the
workflow stays `upload_pending` until a valid private commit receipt exists; without requested publication it finishes
as `compute_complete`. On the login node, retry the printed `upload.py`
commands, or validate/retry completed uploads for the frozen list without running inference:

```bash
python pipeline.py --work-list "$WORKLIST_JSON" --uploads-only
# For failed compute, explicitly resubmit the original frozen list (after checking Slurm):
# sbatch <the printed original resource flags> cluster/pipeline.sbatch --work-list "$WORKLIST_JSON" --retry-failed

python -m unittest discover -s tests -p test_phase4.py -v
```

Local Phase 4 tests exercise balanced assignments, frozen lists, resource flags, mocked submission/requeue/dependency,
lost-response protection, real local signals and lock release, exact tiny DP checkpoint/resume, artifact reuse,
pending uploads, and bounded failure handling. They neither contact Cook nor publish to HF. Full scientific rollout
still requires real pinned inputs, the chosen capability scorer, a GPU/memory pilot, and successful Cook smoke results.

## Layout

```
config.py                shared: system prompt, chat messages, decoding, watermark, length limits, seed
kgw.py                   shared: KGW watermark (logits processor) and detector (z-score)
prep_eli5.py             shared: builds the ELI5 question sets (held-out eval set + generation pool)
detect.py                shared: scores a run folder, writes scores.jsonl + summary.json
upload.py                shared: validated dataset/model artifact uploads, private by default
evaluate.py              saved base/snapshot/final evaluation and reusable evidence analyses
aggregate.py             one CSV with seed summaries and missing/failed records
pipeline.py              sequential artifact-based worker over a frozen work list
prepare_data.py          login-node downloads and allocated offline paired-data preparation
cluster/pipeline.sbatch  one node/GPU/task, module/venv setup, ten-minute warning
cluster/smoke.py         explicit short Cook signal/resume/continuation/connectivity test
teacher/generate.py      teacher: answers questions, optionally watermarked
teacher/generate.sbatch  Cook job for teacher/generate.py (resumable, self-resubmitting)
teacher/filter.py        teacher: filters answers into training sets shared by all δ
data/eli5/               question sets from prep_eli5.py (not in git)
runs/<run>/              outputs, one folder per run (not in git; data goes to Hugging Face)
```

Run everything from the repo root (`python -m teacher.generate ...`, `python detect.py ...`)
so the shared modules import.

## config.py: one source of truth

`config.py` holds every setting that must be identical across generation, training and evaluation.
Import it; never redefine these values elsewhere. Changing one means regenerating everything downstream.

| Setting | Value |
|---|---|
| `SYSTEM_PROMPT` | "You are a knowledgeable and friendly assistant. Answer the user's question with a clear, detailed explanation written in 3 to 5 paragraphs of natural prose. Do not use bullet points, headings, or lists." |
| `build_messages(q)` | `[{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": q}]`; the system message is always passed explicitly |
| `render(tok, q)` | the prompt text: `tok.apply_chat_template(build_messages(q), tokenize=False, add_generation_prompt=True)` |
| `check_tokenizers(t, s)` | prints the rendered prompt; stops unless teacher and student render it identically and have the same vocab |
| Decoding | temperature 0.7, top-p 0.95, max 512 new tokens, sampling |
| Watermark | key `15485863`, γ 0.25, context width 1; δ per run, `DELTAS = [0, 1, 2, 4]` |
| Lengths | answers 200–512 tokens (`MIN_ANSWER_TOKENS`, `MAX_ANSWER_TOKENS`), `MAX_SEQ_LEN` 640 |
| `SEED` | 42 |
| `TEACHER`, `STUDENT` | `HuggingFaceTB/SmolLM2-1.7B-Instruct`, `HuggingFaceTB/SmolLM2-360M-Instruct` |

Rendered prompt (identical for teacher and student, printed at the start of every generation job):

```
<|im_start|>system
You are a knowledgeable and friendly assistant. Answer the user's question with ... or lists.<|im_end|>
<|im_start|>user
Why is the sky blue?<|im_end|>
<|im_start|>assistant
```

## Questions: `prep_eli5.py`

- **Source:** [`sentence-transformers/eli5`](https://huggingface.co/datasets/sentence-transformers/eli5), config `pair`,
  split `train` (325,475 rows). Only the `question` column; the human answers are discarded.
- **Cleaning:** strip whitespace, drop questions with URLs (23), keep 5–60 words (8,310 dropped), drop duplicates after
  lowercasing and removing punctuation (2,642). No NSFW filter.
- **Split:** shuffle with seed 42. The first 1,000 are `data/eli5/eval_heldout.jsonl`, never used for training.
  The other 313,500, in shuffled order, are `data/eli5/pool.jsonl`.
- **Format:** one `{"question_id", "question"}` per line. `question_id` is the row index in the ELI5 `pair` train split.
- **Deterministic:** rerunning gives identical files. md5: `pool.jsonl` `4a3becd52029ea1a93030f2cac9c5d28`,
  `eval_heldout.jsonl` `f2be1f3fe3edc2cb7fd659da22aa1883`.

Generation uses the first `--n-prompts` questions of the pool (20,000 for now), so a run can be extended later
by raising `--n-prompts`.

## Teacher generation: `teacher/generate.py`

- **Model:** SmolLM2-1.7B-Instruct (revision `31b70e2`), fp32, batch size 12. Batch 16 runs out of memory on 11 GB
  GPUs with 512-token answers.
- **Same questions, same randomness at every δ:** every run answers the same questions in the same order, with the
  same random draws (seeded per batch from `SEED`). Only δ differs between runs.
- **Output row** (`generations.jsonl`):
  ```json
  {"question_id": 151651, "question": "Why isn't the Rising Sun Flag ...?", "answer": "...",
   "num_answer_tokens": 481, "finished_with_eos": true, "token_ids": [...]}
  ```
  `token_ids` are the answer's SmolLM2 token ids, EOS stripped. `finished_with_eos` is false if the answer hit
  the 512-token limit.
- **`config.json`** next to every run: all settings (system prompt, decoding, watermark, seed, model, questions file,
  batch size, vocab size, git commit).

### KGW watermark

Kirchenbauer et al. 2023, "A Watermark for Large Language Models".
At each step the vocabulary (49,152 tokens) is split into a green list (fraction γ) and a red list,
seeded by the secret key and the **previous token** (context width 1, like the paper's "simple_1"/LeftHash).
δ is added to the green logits before temperature and top-p. δ = 0 is the unwatermarked control (same code path, no bias).

Seeding: `torch.Generator().manual_seed((key * 1_000_003 + prev_token) % 2**63)`, then
`torch.randperm(vocab)[:γ·vocab]`, always on CPU, so GPU generation and CPU detection agree. This is our own seed
formula: same idea as the reference implementation, but not bit-identical to it.

## Filtering: `teacher/filter.py`

```bash
python -m teacher.filter runs/eli5_1.7b_kgw_d{0,1,2,4}_g25
```

Applies the same filters to every run, in order:
1. **Length:** 200 ≤ tokens ≤ 512 and finished with EOS.
2. **Repetition:** some word 4-gram occurs more than `config.MAX_NGRAM_REPEATS` (5) times, or distinct 4-grams /
   all 4-grams < 0.5. The limit was 3 at first; that also dropped answers that naturally repeat a topic phrase
   (e.g. "the rising sun flag"), and left only 4,171 of 20,000 questions usable in all four runs (6,526 at 5).
   Changing it needs no regeneration, only re-running the filter.
3. **Formatting:** more than 2 lines starting with `-`, `*`, `#` or `N.`.

Then it keeps only questions that survived in **all** runs given and writes each run's answers to
`<run>/train.jsonl` in question-pool order (the pool is already shuffled with seed 42). The first k lines of every
run's `train.jsonl` are the same k questions, so the nested training subsets (10k, 25k, 50k, 100k) are prefixes.
Generation follows the pool order too, so extending the runs only appends. Re-asking (below) adds questions to the
shared list wherever they fall in pool order, so re-run the filter after the last round and before training: a
subset from an earlier `train.jsonl` isn't stable. `<run>/filter_log.json` counts what
each filter removed, and the truncation rate. If more than 20% of answers hit 512 tokens, the plan is to raise
`MAX_NEW_TOKENS` to 640 and regenerate.

### Re-asking the questions that failed in one run

Questions usable in all four runs are few, because each run loses different questions (δ=4 loses the most). To get
more, the teacher answers again **only** the questions that fail in exactly one run, and **only in that run**. The
other three runs already have a good answer for it, so one new good answer makes it usable everywhere.

```bash
# 1. Where the four finished runs are (Cook, or downloaded from Hugging Face): list what to re-ask in round 1.
python -m teacher.filter runs/eli5_1.7b_kgw_d{0,1,2,4}_g25 --retry-round 1
#    -> <run>/retry_ids_round1.json per run, and "N questions usable in all 4 runs". Share the files (upload.py does).

# 2. Re-ask. One job per run and shard; --shard K/S splits a list so several people can share it (δ=4 has ~70% of round 1).
sbatch --job-name=retry_d4_s1 teacher/generate.sbatch --run-dir runs/eli5_1.7b_kgw_d4_g25 --delta 4 \
    --retry-ids runs/eli5_1.7b_kgw_d4_g25/retry_ids_round1.json --round 1 --shard 1/4

# 3. When every shard is finished (<run>/retries_r1_s*.DONE), put the files in one place and filter again;
#    it prints the new shared count and, with --retry-round 2, the questions still failing in exactly one run.
python -m teacher.filter runs/eli5_1.7b_kgw_d{0,1,2,4}_g25 --retry-round 2
```

Repeat until there are enough shared questions (about 8,000 answers in round 1, fewer in later rounds), then run the
filter once more without `--retry-round` and train.

- **Where answers go:** the re-asked answers are in `<run>/retries_r<round>[_s<K>of<S>].jsonl` (same row format plus
  `round`). `generations.jsonl` is never changed. For each question the filter uses the original answer if it passes,
  else the first re-asked one that passes; `train.jsonl` rows from a re-ask have a `round` field, and `filter_log.json`
  has `rescued_by_retry`.
- **Same 2-hour rules as the first generation:** the job resubmits itself 5 min before its time limit, skips questions
  already in its `retries_*.jsonl` and writes a `.DONE` marker when finished. The re-asking uses seeds the first run
  never used, and a list file is never overwritten (the filter refuses a round number that exists).
- **Uploads:** with `HF_REPO` set a re-asking job uploads only `retries_r*.jsonl` and the lists (`upload.py
  --retries-only`), so someone's old local `train.jsonl` can't overwrite a newer one. Several people can upload to the
  same repo, their shard files have different names. To merge, download the repo into the run dir and run the filter.
- **Selection:** a re-asked answer is kept because it passed the filters, so the data is a little selected. Earlier
  numbers show kept answers have almost the same watermark strength as all answers (δ=4: mean z 18.35 vs 18.54), but
  check it again on the final `train.jsonl` and say so in any report.

## Detection: `detect.py`

For each answer, count green tokens among its unique `(previous token, token)` pairs (repeats are
counted once, as in Sander et al. 2024, so repetitive text doesn't inflate the score). The first answer
token is skipped because its previous token is part of the prompt. Then a one-sided z-test:

```
z = (n_green - γ·n) / sqrt(n·γ·(1-γ)),   p = P(N(0,1) > z)
```

```bash
python detect.py runs/eli5_1.7b_kgw_d{0,1,2,4}_g25 --null-run runs/eli5_1.7b_kgw_d0_g25
```

prints mean/median z, the share detected at z > 4, and ROC-AUC against the δ=0 run, and writes
`scores.jsonl` / `summary.json` into each run. `--min-tokens` skips answers with fewer scored pairs (default 16).

It also prints a **pooled** z and p-value (`pool z`, `pool p`; `pooled_*` in `summary.json`): one z-test over the unique
(previous token, token) pairs of all scored answers together, each pair counted once across the whole run. A weak
watermark that no single answer shows can still be significant over many answers; the controls (δ=0 student, wrong
key, untrained student) should give a pooled z near 0.
`--min-answer-tokens N` leaves answers shorter than N tokens out of every summary statistic (default 0 = none; use
200, `config.MIN_ANSWER_TOKENS`, for student answers, the same for all students and controls). `scores.jsonl` keeps
all answers (with `num_answer_tokens`), and the table and `summary.json` (`n_skipped_short`) say how many were left out.

**Scoring a student:** the green lists are defined over SmolLM2 token ids, so score the student's own `token_ids`
(same tokenizer). Write its answers in the same `generations.jsonl` format with a `config.json` holding the teacher's
`{"delta", "gamma", "key", "vocab_size"}`, then `python detect.py runs/student_d2 --null-run runs/student_d0`.
Or from Python:

```python
from kgw import GreenList, score
import config
green = GreenList(config.KEY, config.GAMMA, vocab_size=49152)
print(score(token_ids, green))  # {'n_scored', 'n_green', 'z', 'p'}
```

- **Held-out questions:** evaluate students on `data/eli5/eval_heldout.jsonl` only.
- **Controls:** the student trained on δ=0 data, and any student scored with a wrong key, should give z ≈ 0.

## Pilot results (first 480 questions, all four δ)

| δ | mean z | detected (z>4) | AUC vs δ=0 | truncated at 512 | kept by filters |
|---|---|---|---|---|---|
| 0 | -0.02 | 0.0% | 0.500 | 14.6% | 339 (71%) |
| 1 | 3.58 | 35.4% | 0.993 | 16.9% | 320 (67%) |
| 2 | 8.49 | 99.6% | 1.000 | 17.7% | 330 (69%) |
| 4 | 18.79 | 100.0% | 1.000 | 46.5% | 213 (44%) |

- **Detection:** long ELI5 answers (~320 scored pairs) make the watermark much easier to detect than in the Alpaca
  pilot. A wrong key (`--key 42`) gives mean z ≈ 0 for every δ.
- **δ=4 degrades the text:** about half its answers loop on repeated sentences until the 512-token limit, so raising
  the limit to 640 wouldn't help. δ 0–2 stay under the 20% truncation threshold, so 512 stays.
- **Shared training set is small:** each run's answers are separate samples, so filtering removes different questions
  in each run. Questions kept in all four runs: 108/480 (22%); in δ 0, 1, 2 only: 207/480 (43%). At 20,000 questions
  that is ~4,400 (or ~8,600) shared training examples, below the 10k subset.
- **Repetition rule:** "a 4-gram more than 3 times" removes ~15% of good δ=0 answers, mostly for repeating the topic
  phrase (e.g. "the bending of light"). With "more than 5 times", the share kept in all four runs is 32%, in δ 0–2 60%.
  The repo now uses 5 (`config.MAX_NGRAM_REPEATS`).
- **Speed:** 480 questions in ~20 minutes per run (~165 tok/s), so 20,000 take ~14 GPU-hours per run.

## Data on Hugging Face

Finished runs go to private Hugging Face dataset repos, one per run, made by `upload.py`
(e.g. `cs684-team09/eli5-1.7b-kgw-delta2`). A repo has `generations.jsonl` (all answers, the default config),
`train.jsonl` (filtered, config `"train"`), `config.json`, `filter_log.json`, and detection results if present.

**Automatic uploads while generating:** submit with `HF_REPO` set and every job uploads its run when it ends
(`upload.py --partial`), so the repo is at most one job (~1.5 h) behind. The dataset card's "Status" line shows
progress ("in progress, N of 20000 answers"). Answers are appended in question order and never change, so teammates
can start on the first N while generation continues.

```bash
sbatch --export=ALL,HF_REPO=cs684-team09/eli5-1.7b-kgw-delta2 --job-name=eli5_d2 teacher/generate.sbatch \
  --run-dir runs/eli5_1.7b_kgw_d2_g25 --delta 2 --n-prompts 20000
```

Manually (login node or laptop; `--partial` for an unfinished run):

```bash
python upload.py runs/eli5_1.7b_kgw_d2_g25 --repo cs684-team09/eli5-1.7b-kgw-delta2   # creates the repo if needed
hf download cs684-team09/eli5-1.7b-kgw-delta2 --repo-type dataset --local-dir runs/eli5_1.7b_kgw_d2_g25
```

or `datasets.load_dataset("cs684-team09/eli5-1.7b-kgw-delta2", split="train")` for all answers so far
(`"train"` as the second argument for the filtered set, once `teacher/filter.py` has run).

**Access:** the repos are private to the `cs684-team09` Hugging Face organization: members can see them, nobody else.
To download, join the org, create your own token (Read is enough) and run `hf auth login`. To upload, the token needs
write and repo-creation permissions on `cs684-team09` (fine-grained tokens: "Org permissions").

**Student results:** a finished student run goes to a private *model* repo (the LoRA adapter, plus `eval/` and
`eval_base/` with the answers and detection scores if present; checkpoints are never uploaded), from the login node or
laptop: `python upload.py runs/student_d2_eps3_seed0 --repo cs684-team09/student-d2-eps3`. The card lists the teacher
data, privacy setting, training settings and the scores.

**Student:** `student/train.py --data cs684-team09/eli5-1.7b-kgw-delta2 --data-revision <full-commit>` reads `train.jsonl` and `config.json` straight
from the Hugging Face repo (or from a local run dir). Jobs run offline, so run
`hf download <repo> --repo-type dataset` once on the login node and the job reads it from the cache. The run's
`config.json` records the data's commit (`data_revision`). `student/generate.py` answers
`data/eli5/eval_heldout.jsonl` (made by `prep_eli5.py`) with the same prompt and sampling as the teacher, no watermark.

**Pilot runs (360M teacher, Alpaca, 200 prompts):** the earlier `runs/gen_kgw_d{0,1,2,4}_g25/` are still in git.
They use the old format (`id`, `prompt`, `response`, `n_tokens`, `finished`) and the old setup (no system prompt,
256 tokens), so don't mix them with the ELI5 runs; `student/train.py` can no longer read them.

## Running on Cook

See `CLAUDE.md` and `Cook GPU Cluster Quick Guide.pdf` for cluster rules.

**One-time setup on the login node** (the venv `~/venvs/cs684` must already be set up as in the guide;
jobs run with `HF_HUB_OFFLINE=1`, so nothing downloads inside a job):

```bash
module load llm-r580-llamacpp/2026.10 && source ~/venvs/cs684/bin/activate
hf download HuggingFaceTB/SmolLM2-1.7B-Instruct --exclude "onnx/*"   # 3.2 GB; the ONNX exports add 17 GB we don't use
hf download HuggingFaceTB/SmolLM2-360M-Instruct                    # the student; generate.py checks its tokenizer
# Prepare legacy ELI5 question files in a compute allocation after caching their source data.
# The three-command HF workflow above already prepares its own questions inside the worker.
```

**Hugging Face token** (for uploading, and for downloading private repos): create a token at
https://huggingface.co/settings/tokens (type **Write** to upload, **Read** is enough to download), then run
`hf auth login` on the login node. If pasting into the hidden prompt fails with `400 Bad Request`, the paste added
invisible characters; paste it again. Never put the token in the code or in git.

**Submit one job per watermark strength** (uploading to Hugging Face after every job, see "Data on Hugging Face"):

```bash
cd ~/dp-radioactivity && mkdir -p logs
for d in 0 1 2 4; do
  sbatch --export=ALL,HF_REPO=cs684-team09/eli5-1.7b-kgw-delta$d --job-name=eli5_d$d teacher/generate.sbatch \
    --run-dir runs/eli5_1.7b_kgw_d${d}_g25 --delta $d --n-prompts 20000
done
```

20,000 questions take about 14 GPU-hours per run (~150–180 tok/s, ~380 tokens per answer), so ~10 chained jobs of
1h25m each. `python -m teacher.generate --help` lists the flags.

**Monitoring and copying back:**

- `squeue -u $USER` shows the queue.
- `tail -f logs/eli5_d2-<jobid>.out` follows a log. It shows the rendered prompt and GPU name, then one line per batch
  with tok/s, ms/step and peak GPU memory.
- `rsync -av --exclude .lock cook:~/dp-radioactivity/runs/ ./runs/` copies the results back to the laptop.

**Resuming:** answers are appended one batch at a time.
- **Restart:** a restarted job skips finished questions. 5 minutes before the time limit the job resubmits itself
  (tested on Cook: a run interrupted twice gives the same answers as an uninterrupted one, no duplicates).
- **No babysitting needed:** the chain of jobs continues by itself until `DONE`. Check `squeue -u $USER` about once
  a day to catch crashes.
- **Crashes:** a job that dies for another reason (node failure, out of memory) doesn't resubmit itself. Submit the
  same command again and it continues where it stopped.
- **Done:** `DONE` marks a finished run.
- **Changed settings:** restarting with different settings is refused. `--n-prompts` is the exception: raise it and
  delete `DONE` to extend a run, and earlier answers stay the same.
- **Concurrent runs:** two jobs can't write to the same run folder (lock file).

**Known issues:**
- **Broken GPU:** GPU 3 on cook033 is broken (`nvidia-smi`: "Unknown Error"). A job assigned to it silently runs on CPU
  (~35 tok/s, log shows `device: cpu`). `generate.sbatch` excludes cook033 (in the script, so resubmitted jobs keep it).
- **fp16:** don't use `--fp16` on these GPUs (GTX 1080 Ti / TITAN X are very slow at fp16); fp32 is the default.
- **Memory:** batch 12 peaks at 9.4 GB of 11 GB on the batches with the longest questions (144 prompt tokens + 512).
  `generate.sbatch` sets `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` against fragmentation; occasional
  `CUDACachingAllocator ... OOM` warnings in the log are retries, not failures. A real out-of-memory error ends with
  a `torch.OutOfMemoryError` traceback.
