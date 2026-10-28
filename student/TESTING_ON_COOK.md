# Testing the student on Cook

A first test of `student/train.py` on a Cook GPU: does it run, fit in memory, and how fast is it.
It uses the 200 teacher answers already in the repo (`runs/gen_kgw_d4_g25/`), so the numbers mean nothing.
It only checks the code. Outputs go in `runs/test/`, which git ignores.

## 1. Copy the code to Cook (on the laptop)

```bash
rsync -av --exclude logs --exclude runs/test --exclude __pycache__ ~/dp-radioactivity/ cook:~/dp-radioactivity/
```

This copies the code, `.git` (so jobs log the commit; commit first, or it shows as `-dirty`) and the teacher data
in `runs/`. Run it again after every code change. Don't add `--delete`: it would wipe results that are only on Cook.

Once you have an SSH key on GitHub (`ssh-keygen -t ed25519`, add `~/.ssh/id_ed25519.pub` under GitHub → Settings →
SSH keys), you can use `git clone git@github.com:cs684-team09/dp-radioactivity.git` / `git pull` on Cook instead.
GitHub doesn't accept passwords for git over https.

## 2. One-time setup (on the Cook login node)

```bash
ssh cook
cd ~/dp-radioactivity && ls student/ runs/   # student/*.py, *.sbatch and runs/gen_kgw_d*_g25 should be there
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

Download the student model once. The Hugging Face cache lives in your own `~`, so teammates' downloads don't count:

```bash
hf download HuggingFaceTB/SmolLM2-360M-Instruct
```

## 3. Submit the test jobs (~10 min each)

```bash
mkdir -p logs
sbatch --job-name=test_nodp student/train.sbatch \
  --run-dir runs/test/student_d4_nodp --data runs/gen_kgw_d4_g25 --epochs 1
sbatch --job-name=test_dp student/train.sbatch \
  --run-dir runs/test/student_d4_eps3 --data runs/gen_kgw_d4_g25 --epochs 1 --dp --epsilon 3
```

With only 200 examples, keep the default `--batch-size 32`. The batch size must be well below the number of examples.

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

Find problems in all logs at once:

```bash
grep -iE "error|out of memory|device: cpu|Traceback" logs/*.out
```

A finished run has `runs/test/<run>/DONE` (step count and final ε) and `adapter/`.
