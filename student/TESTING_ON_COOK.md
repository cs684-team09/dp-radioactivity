# Testing the student on Cook

A first test of `student/train.py` on a Cook GPU: does it run, fit in memory, and how fast is it.
It trains on a teacher run from Hugging Face (`cs684-team09/eli5-1.7b-kgw-delta4`), which must already contain
the filtered `train.jsonl` (`python -m teacher.filter`, then `upload.py`). The old pilot runs in `runs/gen_kgw_*`
no longer work with `train.py`: they are in the old format and have no `train.jsonl`.
It only checks the code, so the numbers mean nothing. Outputs go in `runs/test/`, which git ignores.

## 1. Copy the code to Cook (on the laptop)

```bash
rsync -av --exclude logs --exclude runs/test --exclude __pycache__ ~/dp-radioactivity/ cook:~/dp-radioactivity/
```

This copies the code and `.git` (so jobs log the commit; commit first, or it shows as `-dirty`). Run it again after every code change. Don't add `--delete`: it would wipe results that are only on Cook.

Once you have an SSH key on GitHub (`ssh-keygen -t ed25519`, add `~/.ssh/id_ed25519.pub` under GitHub → Settings →
SSH keys), you can use `git clone git@github.com:cs684-team09/dp-radioactivity.git` / `git pull` on Cook instead.
GitHub doesn't accept passwords for git over https.

## 2. One-time setup (on the Cook login node)

```bash
ssh cook
cd ~/dp-radioactivity && ls student/   # student/*.py and *.sbatch should be there
```

Load the environment and check that opacus and peft are installed:

```bash
module purge && module load llm-r580-llamacpp/2026.10 && source ~/venvs/cs684/bin/activate
python -c "import opacus, peft; print(opacus.__version__, peft.__version__)"
```

If opacus is missing, install it without dependencies, so pip doesn't install its own torch:

```bash
pip install --no-deps opacus opt_einsum scipy
```

Download the models and the teacher data once. The Hugging Face cache lives in your own `~`, so teammates'
downloads don't count. The data repos are private: join the `cs684-team09` org and run `hf auth login` first.
The teacher model is needed too, because `train.py` checks that its tokenizer matches the student's.
Set `DATA_COMMIT` to the actual full 40-character commit of the filtered dataset before downloading it.

```bash
hf download HuggingFaceTB/SmolLM2-360M-Instruct
hf download HuggingFaceTB/SmolLM2-1.7B-Instruct --exclude "onnx/*"
hf download cs684-team09/eli5-1.7b-kgw-delta4 --repo-type dataset --revision "$DATA_COMMIT"
```

## 3. Submit the test jobs (~10 min each)

Use the same `DATA_COMMIT` for submission below. Bare HF repository inputs require `--data-revision`; alternatively use a pinned reference JSON
as described in README.md. Do not use `main` or a shortened SHA for the experiment inputs.
Prepare a separate clean validation question/answer set and held-out evaluation questions, and set `VALIDATION_REF`
and `EVAL_REF` to their local files or pinned reference JSON files. All three splits must be disjoint by ID and
normalized text. The old question-preparation script does not create clean validation answers automatically.
New Phase 2 runs need fresh directories; older recovery checkpoints use different mechanism semantics.

```bash
mkdir -p logs
sbatch --job-name=test_nodp student/train.sbatch \
  --run-dir runs/test/student_d4_standard_v2 --data cs684-team09/eli5-1.7b-kgw-delta4 \
  --data-revision "$DATA_COMMIT" --epochs 1 --mode standard \
  --validation "$VALIDATION_REF" --eval-prompts "$EVAL_REF"
sbatch --job-name=test_dp student/train.sbatch \
  --run-dir runs/test/student_d4_eps3_v2 --data cs684-team09/eli5-1.7b-kgw-delta4 \
  --data-revision "$DATA_COMMIT" --epochs 1 --mode dp --epsilon 3 \
  --validation "$VALIDATION_REF" --eval-prompts "$EVAL_REF"
```

If the repo has only a few hundred filtered examples, keep the default `--batch-size 32`. The batch size must be
well below the number of examples. If the log says examples are longer than `--max-len`, see "Problem in the log".

## 4. Watch them

```bash
squeue -u $USER                # ST: PD = waiting, R = running; gone = finished or crashed
tail -f logs/test_dp-*.out     # follow a log live (Ctrl+C stops watching, not the job)
```

A healthy training log:

```
job 123456 on cook012, commit 81217e3..., args: ...
device: NVIDIA GeForce GTX 1080 Ti      <- must not say "cpu"
200 examples, 7 steps, ... trainable params
... dp AdamW, reference sigma ..., noise std on sum ...
step 7/7: loss ..., epsilon 3.00, 4.2 min
checkpoint at step 7
done: {'steps': 7, 'epsilon': 2.99...}
```

Note the minutes per step: that sets how long the real runs take.

| Problem in the log | Fix |
|---|---|
| `device: cpu` | `scancel <jobid>` and resubmit; the job landed on a broken GPU |
| `CUDA out of memory` | try `--micro-batch-size 4` in a new run directory; microbatch changes are part of run identity |
| `configuration differs` | settings changed for an existing run dir: use a new `--run-dir` |
| `No module named opacus` | do the opacus install in step 2 |
| `another train.py is already running` | that run is already in the queue (`squeue -u $USER`) |
| `cannot load ... exact revision` | not in the org, not logged in, or that exact revision isn't cached (step 2) |
| `overlaps` | use disjoint training/validation/evaluation questions |
| `examples are longer than --max-len` | a long question plus a 512-token answer exceeds `config.MAX_SEQ_LEN`; report the count and the longest to the team (don't just raise `--max-len`) |

Find problems in all logs at once:

```bash
grep -iE "error|out of memory|device: cpu|Traceback" logs/*.out
```

A finished run has `runs/test/<run>/DONE` (step count and final ε) and `adapter/`.

For the new sequential experiment worker, follow [Phase 4 in the README](../README.md#phase-4-one-sequential-cook-worker-per-person).
Its opt-in short smoke tests the actual timeout signal, DP checkpoint/resume, requeue (or a dependent continuation),
and compute-node HF connectivity. Local tests do not verify Cook behavior. Production workers request one node,
one GPU, and one task with a ten-minute warning; the short smoke uses five-minute allocations and a two-minute warning.
Do not launch a full matrix before completing that smoke and a model/memory pilot. Automatic publication remains
pending when compute-node HF access is unavailable; local results remain in persistent home storage.
