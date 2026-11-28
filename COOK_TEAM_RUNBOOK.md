# Run the KGW student study on Cook

Each teammate takes **one teacher watermark strength**: δ=0, 1, 2, or 4. The δ=0 data is the clean control. Each delta produces **four student runs**: standard training and differential privacy (DP) at ε=8, 3, and 1. Agree on who owns each delta before submitting. If the completed δ=2 runs already cover your study, reuse them.

The shared setup uses 10,000 training examples, two epochs, and seed 0. It evaluates watermark detection on generated answers and in reading mode. Run the following commands in order on the **Cook login node**. Slurm runs the training and evaluation on compute nodes.

## 1. Update the repository and activate Python

```bash
cd ~/dp-radioactivity
git fetch origin
git switch combined-pipeline
git pull --ff-only origin combined-pipeline

module purge
module load llm-r580-llamacpp/2026.10
source ~/venvs/cs684/bin/activate

hf auth whoami
```

If the venv is missing, set it up using your course's Cook guide. See the [README's Cook notes](README.md#running-on-cook). If HF authentication fails, run `hf auth login`. You need read access to the team's prepared dataset and write access to the private results repo. If Git stops because of local edits, preserve them and resolve the conflict before continuing.

## 2. Edit `core4-grid.json` and prepare the data

Open `experiments/specs/core4-grid.json` in your own Cook checkout. Keep one entry in the `datasets` list and edit its four values together. The file is already set to δ=2.

| Your delta | `name` | `data.repo_id` | `data.revision` | `watermark.parameters.delta` |
|---|---|---|---|---:|
| 0 | `clean` | `cs684-team09/eli5-1.7b-kgw-delta0` | `cc49744ea38d27346ae91a6d31b853b1de783141` | 0 |
| 1 | `kgw-d1` | `cs684-team09/eli5-1.7b-kgw-delta1` | `459cea4ef94dac19f73e83be4abd6bc57b3961bd` | 1 |
| 2 | `kgw-d2` | `cs684-team09/eli5-1.7b-kgw-delta2` | `6d4d9e090d664d8dd3a94898be9edc61ea7cadf3` | 2 |
| 4 | `kgw-d4` | `cs684-team09/eli5-1.7b-kgw-delta4` | `e123492768de85a64854f298638f62da54515352` | 4 |

Keep `data.filename` as `"train.jsonl"`. Leave the evaluation placeholders in place. `prepare` fills in the real references in a new file called `prepared.json`. Keep your delta edit in your own checkout so it doesn't change anyone else's assignment.

Set the folder name to match the delta you chose, then submit preparation. Coordinate with teammates to avoid publishing prepared files to the same HF dataset repo at the same time.

```bash
delta=2  # Set this to the same delta you entered in core4-grid.json.
study="runs/eli5-kgw-d${delta}-n10k-e2-s0"

HF_HUB_OFFLINE=0 python experiments.py prepare experiments/specs/core4-grid.json \
  --out "$study/prepared.json" \
  --data-repo cs684-team09/eli5-smollm2-1.7b-kgw-train10k-val1k-eval1k
```

`prepare` submits a CPU job that creates the training, validation, and evaluation files, uploads them to HF, and writes `prepared.json` with their exact locations. Wait for it to finish. If you already prepared data for the same recipe, use its existing `prepared.json`.

```bash
ls -l "$study/prepared.json"
# If the file is missing, check the job log once it exists.
tail -n 30 "$study"/prepare-*.out
```

`load` downloads the **already prepared** files and model weights into **your account's cache** so your jobs can read them. “Shared” means the files live in the team's Hugging Face repo. Each teammate's jobs use their own account's cache. `load` then saves `team-spec.json`, the recipe passed to Slurm.

```bash
HF_HUB_OFFLINE=0 python experiments.py load "$study/prepared.json" \
  --out "$study/team-spec.json" \
&& python experiments.py expand "$study/team-spec.json" --validate-inputs
```

Check for **four training runs** with your dataset label (`clean`, `kgw-d1`, `kgw-d2`, or `kgw-d4`).

## 3. Get a Cook smoke proof

The short smoke test verifies GPU startup, checkpoint recovery, and requeueing for your account and current code. Run it when your account has no active or pending jobs. If you already have a passed proof for this code, set `smoke` to that proof's directory and use it in step 4.

```bash
squeue -u "$(id -un)"
smoke="runs/cook-smoke-team-$(date +%Y%m%d-%H%M%S)"
python -m cluster.smoke submit --directory "$smoke" --continuation requeue
```

Wait for the job to finish, then check the proof. Continue when it says `"state": "passed"`.

```bash
cat "$smoke/cook-proof.json"
```

## 4. Preview and submit

Use the following if your Cook account can run four GPU jobs concurrently. Each job uses one GPU for one configuration. For **one GPU**, remove `--parallel --max-active-jobs 4` and the worker will run the four configurations sequentially. To submit just one configuration, remove those parallel options and add `--run-id RUN_ID`, using an ID from `expand`.

```bash
python experiments.py submit "$study/team-spec.json" \
  --runs-root "$study/students" \
  --parallel --max-active-jobs 4 \
  --cook-proof "$smoke/cook-proof.json" \
  --dry-run
```

After reviewing the preview, submit with the same GPU options you chose above.

```bash
python experiments.py submit "$study/team-spec.json" \
  --runs-root "$study/students" \
  --parallel --max-active-jobs 4 \
  --cook-proof "$smoke/cook-proof.json"
```

Slurm prints the accepted job IDs. You can disconnect after submission returns. Keep this checkout's Python and batch scripts unchanged while the jobs run so requeued workers can resume.

## 5. Check status and results

From `~/dp-radioactivity`, with the same venv active, set `study` to your delta's path again if you opened a new terminal.

```bash
# Example for delta 2. Use your assigned delta after d.
study=runs/eli5-kgw-d2-n10k-e2-s0
squeue -u "$(id -un)"
python experiments.py status "$study/team-spec.json" \
  --runs-root "$study/students" --slurm

# Run once the worker logs exist. Ctrl+C stops viewing the logs.
tail -n 30 -F "$study"/students/workers/*/slurm-*.out
```

| Status | Meaning |
|---|---|
| `PD` in Slurm | Waiting to start or resume |
| `R` in Slurm | The worker has an allocation |
| `fully_complete` in pipeline status | Training, evaluation, and HF publication finished |
| `upload_pending` in pipeline status | Compute finished. Use the printed upload retry command in a CPU job with `sbatch cluster/tasks.sbatch python upload.py ...`. |
| `failed` in pipeline status | Check the worker's log for the error before retrying. |

Each published configuration has a folder under `students/` in HF repo `cs684-team09/eli5-kgw-dp-students-360m-n10k-e2-s0`. Look for `publication.json` in that folder. Its `evaluation_index.json` links the generated-answer evaluations and includes the reading-mode report. Once all teammates' configurations are published, one teammate can [run team aggregation](README.md#5-aggregate-manually-after-the-required-configurations-have-published).
