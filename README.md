# dp-radioactivity

CS684 team project: does a KGW text watermark survive distillation into a student model
("radioactivity"), and does training the student with DP-SGD change that?

This README covers the **teacher** side: generating watermarked and unwatermarked question/answer
data, and detecting the watermark. The student (distillation + DP-SGD) goes in `student/`.

## Layout

```
kgw.py                   shared: KGW watermark (logits processor) and detector (z-score)
detect.py                shared: scores a run folder, writes scores.jsonl + summary.json
teacher/generate.py      teacher: answers prompts, optionally watermarked
teacher/generate.sbatch  Cook job for teacher/generate.py (resumable, self-resubmitting)
upload.py                shared: uploads a finished run folder to a Hugging Face dataset repo
runs/<run>/              outputs, one folder per run (not in git; data goes to Hugging Face, see "Data")
```

Run everything from the repo root (`python -m teacher.generate ...`, `python detect.py ...`)
so the shared `kgw.py` imports.

## Teacher setup

| | |
|---|---|
| Model | [`HuggingFaceTB/SmolLM2-1.7B-Instruct`](https://huggingface.co/HuggingFaceTB/SmolLM2-1.7B-Instruct) (revision `31b70e2`), fp32, batch size 16 (`--model smollm2-1.7b`, the default) |
| Prompts | [`tatsu-lab/alpaca`](https://huggingface.co/datasets/tatsu-lab/alpaca), `train` split, 20,000 random rows (`torch.randperm`, seed 0). Prompt = `instruction`, plus `"\n\n" + input` when `input` is non-empty |
| Chat format | the model's chat template with a single user turn (the template adds its default system prompt, "You are a helpful AI assistant named SmolLM, trained by Hugging Face") |
| Sampling | temperature 0.7, top-p 0.95, max 256 new tokens, seed 0 |

- **Other teachers:** `--model smollm2-360m` (SmolLM2-360M-Instruct, batch size 64) was used for the first pilot runs
  and still works. `--model` also takes any Hugging Face id; short names and default batch sizes are in `MODELS` in
  `teacher/generate.py`.
- **Same prompts at every δ:** every run with the same seed answers the same prompts in the same order, with the
  same random draws. Only δ differs between runs. The first n rows of the permutation are the same for any n,
  so the 200-prompt pilot's prompts are the first 200 of the 20,000.
- **Held-out prompts:** the ~32,000 Alpaca rows not among the 20,000 can be used to evaluate students.
- **Prompt set:** Alpaca may still be replaced; the real prompt set isn't final.

### KGW watermark

Kirchenbauer et al. 2023, "A Watermark for Large Language Models".
At each step the vocabulary (49,152 tokens) is split into a green list (fraction γ) and a red list,
seeded by the secret key and the **previous token** (context width 1). `δ` is added to the green
logits before temperature and top-p. δ = 0 is the unwatermarked baseline (same code path, no bias).

| Parameter | Value |
|---|---|
| key | `15485863` |
| γ (green fraction) | 0.25 |
| δ (strength) | 0, 1, 2, 4 |
| seeding | `torch.Generator().manual_seed((key * 1_000_003 + prev_token) % 2**63)`, then `torch.randperm(vocab)[:γ·vocab]`, always on CPU, so GPU generation and CPU detection agree |

### Detection

For each answer, count green tokens among its unique `(previous token, token)` pairs (repeats are
counted once, as in Sander et al. 2024, so repetitive text doesn't inflate the score). The first answer
token is skipped because its previous token is part of the prompt. Then a one-sided z-test:

```
z = (n_green - γ·n) / sqrt(n·γ·(1-γ)),   p = P(N(0,1) > z)
```

An answer counts as detected at z > 4. Answers with fewer than 16 scored pairs are skipped
(`--min-tokens`); this drops ~25% of Alpaca answers, which are often one word.

## Data

Teacher runs go to private Hugging Face dataset repos, one repo per run, e.g.
`sraghunathan21/smollm2-1.7b-instruct-kgw-delta2` (see "Running on Cook" for uploading and downloading).
`runs/` is no longer committed to git. The 360M pilot runs `runs/gen_kgw_d{0,1,2,4}_g25/` committed earlier are
still in git for now (`student/TESTING_ON_COOK.md` uses them).

Every run folder (and every repo) has the same files. The runs at different δ answer the **same** prompts (same `id`s):

- `generations.jsonl`: one answer per line.
  ```json
  {"id": 41390, "prompt": "Generate a realistic dating profile bio.", "response": "...",
   "token_ids": [...], "n_tokens": 135, "finished": true}
  ```
  - `id` is the Alpaca row index.
  - `token_ids` are the answer's SmolLM2 token ids, with EOS stripped.
  - `finished` is false if the answer hit the 256-token limit.
- `config.json`: every setting that produced the run (model, dataset, δ, γ, key, sampling, vocab size, git commit).
- `scores.jsonl`, `summary.json`: per-answer and per-run detection results.

Results of the **360M pilot** (200 prompts, `python detect.py runs/gen_kgw_d*_g25 --null-run runs/gen_kgw_d0_g25`):

| run | δ | answers scored | mean z | detected (z>4) | AUC vs δ=0 |
|---|---|---|---|---|---|
| gen_kgw_d0_g25 | 0 | 147 | 0.23 | 0.0% | 0.500 |
| gen_kgw_d1_g25 | 1 | 153 | 2.64 | 20.3% | 0.901 |
| gen_kgw_d2_g25 | 2 | 153 | 5.54 | 68.0% | 0.986 |
| gen_kgw_d4_g25 | 4 | 174 | 10.92 | 97.1% | 0.998 |

- **Wrong key:** scoring the δ=2 run with a wrong key (`--key 42`) gives mean z ≈ 0.
- **Longer answers:** among answers with at least 100 scored pairs, δ=2 is detected 95% of the time.

- **1.7B teacher:** the same δ gives a weaker watermark. In a 64-prompt test at δ=2, mean z was 4.2 and 50% of answers
  were detected (vs 5.5 and 68% for 360M): the larger model is more confident, so the bias changes fewer tokens.
  So equal δ doesn't mean equal watermark strength across teachers.
- **Truncation:** ~27% of 1.7B answers hit the 256-token limit (`finished: false`).

## Detecting the watermark in the student

The green lists are defined over **SmolLM2 token ids**, so student text must be scored as SmolLM2 tokens.
All SmolLM2 sizes share the tokenizer, so a SmolLM2-135M/360M student can store its own `token_ids` directly.
For any other student, re-tokenize its text with the SmolLM2 tokenizer.

**Option 1: reuse `detect.py`.** Write the student's answers in the same `generations.jsonl` format, plus a
`config.json` with the teacher's watermark settings:

```json
{"delta": 2.0, "gamma": 0.25, "key": 15485863, "vocab_size": 49152}
```

Then compare against a student trained on the δ=0 data:

```bash
python detect.py runs/student_d2 --null-run runs/student_d0
```

**Option 2: call it from Python:**

```python
from transformers import AutoTokenizer
from kgw import GreenList, score

tok = AutoTokenizer.from_pretrained("HuggingFaceTB/SmolLM2-360M-Instruct")
green = GreenList(key=15485863, gamma=0.25, vocab_size=49152)
ids = tok(student_answer, add_special_tokens=False).input_ids
print(score(ids, green))  # {'n_scored', 'n_green', 'z', 'p'}
```

Notes for the radioactivity experiments:
- **Use held-out prompts.** Evaluate the student on prompts it wasn't trained on (Alpaca rows whose `id`
  isn't in the training runs). Otherwise you partly measure memorization.
- **Expect a weaker signal than the teacher's.** Per-answer z will be lower in the student than in the teacher
  text. Pooling green counts over all unique pairs across many answers (one big test instead of per-answer
  tests) is more sensitive. That pooled test is **not implemented yet**.
- **Controls:** a student trained on δ=0 data, and the student scored with a wrong key, should both give z ≈ 0.

## Running on Cook

See `CLAUDE.md` and `Cook GPU Cluster Quick Guide.pdf` for cluster rules.

**One-time setup on the login node** (the venv `~/venvs/cs684` must already be set up as in the guide;
jobs run with `HF_HUB_OFFLINE=1`, so nothing downloads inside a job):

```bash
module load llm-r580-llamacpp/2026.10 && source ~/venvs/cs684/bin/activate
hf download HuggingFaceTB/SmolLM2-1.7B-Instruct --exclude "onnx/*"   # 3.2 GB; the ONNX exports add 17 GB we don't use
python -c "from datasets import load_dataset; load_dataset('tatsu-lab/alpaca')"
```

**Hugging Face token** (for uploading, and for downloading the private data repos): create a token at
https://huggingface.co/settings/tokens (type **Write** to upload, **Read** is enough to download), then run
`hf auth login` on the login node. If pasting into the hidden prompt fails with `400 Bad Request`, the paste added
invisible characters; type or paste it again. Never put the token in the code or in git.

**Copy the code to Cook** (from the laptop; `git pull` on Cook works too):

```bash
rsync -av --delete --exclude .git --exclude runs --exclude logs ./ cook:~/dp-radioactivity/
```

**Submit one job per watermark strength:**

```bash
cd ~/dp-radioactivity && mkdir -p logs
for d in 0 1 2 4; do
  sbatch --job-name=teacher_d$d teacher/generate.sbatch \
    --run-dir runs/teacher_smollm2-1.7b_kgw_d${d}_g25 --delta $d --n-prompts 20000
done
```

20,000 prompts take about 5 GPU-hours per run (~4 chained jobs of 1h25m each, see "Resuming").

**Upload a finished run** (login node; creates the private repo if it doesn't exist, re-running updates it):

```bash
python upload.py runs/teacher_smollm2-1.7b_kgw_d2_g25 --repo sraghunathan21/smollm2-1.7b-instruct-kgw-delta2
```

It uploads `generations.jsonl`, `config.json`, `scores.jsonl` and `summary.json` (if `detect.py` was run), plus a
dataset card. **Download a run** into the run-folder layout that `detect.py` and `student/train.py --data` expect:

```bash
hf download sraghunathan21/smollm2-1.7b-instruct-kgw-delta2 --repo-type dataset \
  --local-dir runs/teacher_smollm2-1.7b_kgw_d2_g25
```

or load the answers only with `datasets.load_dataset("sraghunathan21/smollm2-1.7b-instruct-kgw-delta2", split="train")`.

`teacher/generate.py --help` lists all flags (`--n-prompts`, `--gamma`, `--key`, `--batch-size`, ...).

**Monitoring and copying back:**

- `squeue -u $USER` shows the queue.
- `tail -f logs/teacher_d2-<jobid>.out` follows a log. It shows the GPU name, then one line per batch with tok/s,
  ms/step and peak GPU memory.
- `rsync -av --exclude .lock cook:~/dp-radioactivity/runs/ ./runs/` copies the results back to the laptop.

**Resuming:** answers are appended one batch at a time.
- **Restart:** a restarted job skips finished prompts. 5 minutes before the time limit the job resubmits itself
  (tested on Cook: a run interrupted twice gives the same answers as an uninterrupted one, no duplicates).
- **Crashes:** a job that dies for another reason (node failure, out of memory) doesn't resubmit itself. Submit the
  same command again and it continues where it stopped.
- **Done:** `DONE` marks a finished run.
- **Changed settings:** restarting with different settings is refused. `--n-prompts` is the exception: raise it and
  delete `DONE` to extend a run, and earlier prompts stay the same.
- **Concurrent runs:** two jobs can't write to the same run folder (lock file).

**Known issues:**
- **Broken GPU:** GPU 3 on cook033 is broken (`nvidia-smi`: "Unknown Error"). A job assigned to it silently runs on CPU (~35 tok/s,
  log shows `device: cpu`). `generate.sbatch` excludes cook033 (in the script, so resubmitted jobs keep it).
- **fp16:** don't use `--fp16` on these GPUs (GTX 1080 Ti / TITAN X are very slow at fp16); fp32 is the default.
- **Memory (1.7B):** batch size 16 peaks at 10.0 GB of 11 GB on the batch with the longest Alpaca prompts (334 tokens);
  most batches use ~8.5 GB. Batch 32 also ran but used 10.4 GB on short prompts, too close to the limit.
  `generate.sbatch` sets `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` against fragmentation; occasional
  `CUDACachingAllocator ... OOM` warnings in the log are retries, not failures.
- **Speed (1.7B, GTX 1080 Ti):** ~100–180 tok/s, ~55 ms per step (~80 ms on batches with long prompts).
