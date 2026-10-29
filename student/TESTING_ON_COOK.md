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
pip install --no-deps opacus opt_einsum
```

Download the models and the teacher data once. The Hugging Face cache lives in your own `~`, so teammates'
downloads don't count. The data repos are private: join the `cs684-team09` org and run `hf auth login` first.
The teacher model is needed too, because `train.py` checks that its tokenizer matches the student's.

```bash
hf download HuggingFaceTB/SmolLM2-360M-Instruct
hf download HuggingFaceTB/SmolLM2-1.7B-Instruct --exclude "onnx/*"
hf download cs684-team09/eli5-1.7b-kgw-delta4 --repo-type dataset
```

## 3. Submit the test jobs (~10 min each)

```bash
mkdir -p logs
sbatch --job-name=test_nodp student/train.sbatch \
  --run-dir runs/test/student_d4_nodp --data cs684-team09/eli5-1.7b-kgw-delta4 --epochs 1
sbatch --job-name=test_dp student/train.sbatch \
  --run-dir runs/test/student_d4_eps3 --data cs684-team09/eli5-1.7b-kgw-delta4 --epochs 1 --dp --epsilon 3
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
DP-SGD: noise multiplier ... for epsilon 3.0 at delta 1e-05
step 7/7: loss ..., epsilon 3.00, 4.2 min
checkpoint at step 7
done: {'steps': 7, 'epsilon': 2.99...}
```

Note the minutes per step: that sets how long the real runs take.

| Problem in the log | Fix |
|---|---|
| `device: cpu` | `scancel <jobid>` and resubmit; the job landed on a broken GPU |
| `CUDA out of memory` | resubmit with `--micro-batch-size 4` (same results, less memory) |
| `doesn't match these args` | settings changed for an existing run dir: use a new `--run-dir` |
| `No module named opacus` | do the opacus install in step 2 |
| `another train.py is already running` | that run is already in the queue (`squeue -u $USER`) |
| `could not be fetched from Hugging Face` | not in the org, not logged in, or the repo isn't downloaded yet (step 2) |
| `examples are longer than --max-len` | a long question plus a 512-token answer exceeds `config.MAX_SEQ_LEN`; report the count and the longest to the team (don't just raise `--max-len`) |

Find problems in all logs at once:

```bash
grep -iE "error|out of memory|device: cpu|Traceback" logs/*.out
```

A finished run has `runs/test/<run>/DONE` (step count and final ε) and `adapter/`.
