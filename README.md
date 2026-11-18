# dp-radioactivity

CS684 team project: does a KGW text watermark survive distillation into a student model
("radioactivity"), and does training the student with DP-SGD change that?

- **Teacher:** SmolLM2-1.7B-Instruct answers ELI5 questions, with a KGW watermark at several strengths (δ = 0, 1, 2, 4).
- **Student:** SmolLM2-360M-Instruct, fine-tuned (with DP-SGD) on those answers.

This README covers the **teacher** side: question sets, generation, filtering and watermark detection.
The student side (DP-SGD training) is in `student/`.

## Layout

```
config.py                shared: system prompt, chat messages, decoding, watermark, length limits, seed
kgw.py                   shared: KGW watermark (logits processor) and detector (z-score)
prep_eli5.py             shared: builds the ELI5 question sets (held-out eval set + generation pool)
detect.py                shared: scores a run folder, writes scores.jsonl + summary.json
upload.py                shared: uploads a finished run folder to a Hugging Face dataset repo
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

**Student:** `student/train.py --data cs684-team09/eli5-1.7b-kgw-delta2` reads `train.jsonl` and `config.json` straight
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
python prep_eli5.py                                               # writes data/eli5/ (check the md5s above)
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
