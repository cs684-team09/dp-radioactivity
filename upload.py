"""Upload a finished run folder to a Hugging Face repo (private unless --public).

Needs a token with write access: run `hf auth login` once on the machine you upload from (or set HF_TOKEN).
Run it where there is internet (the Cook login node or the laptop), not inside a job.
Re-running updates the repo.
A teacher run (teacher/generate.py) goes to a dataset repo; load the answers with `datasets.load_dataset(repo)`.
--partial uploads a run that is still generating (teacher/generate.sbatch does this at the end of every job).
A student run (student/train.py, recognised by the teacher entry in its config.json) goes to a model repo:
the LoRA adapter in adapter/, plus eval/ and eval_base/ (student/generate.py answers and detect.py scores) if present.
It must be finished; checkpoints are never uploaded. Load it with
`PeftModel.from_pretrained(base_model, repo, subfolder="adapter")`.
"""
import argparse
import json
from pathlib import Path

from huggingface_hub import CommitOperationAdd, HfApi

FILES = ["generations.jsonl", "train.jsonl", "config.json", "filter_log.json", "scores.jsonl", "summary.json", "DONE"]
# Re-asking (teacher/generate.py --retry-ids): the new answers, and the lists of questions that were re-asked.
RETRY_GLOBS = ["retries_r*.jsonl", "retry_ids_round*.json"]
# Student run: student/generate.py writes eval/ (trained student) and eval_base/ (--base-only control).
STUDENT_EVAL_DIRS = ["eval", "eval_base"]
STUDENT_EVAL_FILES = ["generations.jsonl", "config.json", "scores.jsonl", "summary.json", "DONE"]


def card(run, cfg, status):
    """Dataset card. The `configs` header makes load_dataset read generations.jsonl (all answers) by default,
    and train.jsonl (filtered, see teacher/filter.py) as the "train" config if it exists."""
    watermark = (f"KGW watermark, delta={cfg['delta']}, gamma={cfg['gamma']} (key in config.json)"
                 if cfg["delta"] else "none (delta=0, unwatermarked baseline)")
    train = "- config_name: train\n  data_files: train.jsonl\n" if (run / "train.jsonl").exists() else ""
    return f"""---
configs:
- config_name: default
  data_files: generations.jsonl
{train}---

# {run.name}

Teacher answers from the dp-radioactivity project (CS684).

- Teacher: `{cfg['model']}`
- Questions: the first {cfg['n_prompts']} of `{cfg['prompts']}` (ELI5 questions, made by prep_eli5.py)
- System prompt: "{cfg['system_prompt']}"
- Watermark: {watermark}
- Sampling: temperature {cfg['temperature']}, top-p {cfg['top_p']}, max {cfg['max_new_tokens']} new tokens, seed {cfg['seed']}
- Code commit: `{cfg.get('git_commit', 'unknown')}`
- Status: {status}

Each line of `generations.jsonl`: `question_id` (row index in the ELI5 `pair` train split), `question`, `answer`,
`num_answer_tokens`, `finished_with_eos` (false if cut at the token limit), `token_ids` (SmolLM2 token ids,
EOS stripped). `train.jsonl` has the answers that passed teacher/filter.py, in the shared training order
(its first k lines are the k-question training subset); `filter_log.json` counts what each filter removed.
`config.json` has every setting; `scores.jsonl` / `summary.json` are detection results, if present.
`retries_r*.jsonl` (if present) are second-chance answers for questions this run failed (extra field `round`);
`train.jsonl` uses the original answer if it passed, else the first re-asked one that passed.
"""


def student_card(run, cfg, done, repo):
    """Model card for a student run: how it was trained, and the detection results if the run has been scored."""
    t = cfg["teacher"]
    privacy = (f"DP-SGD, epsilon {done['epsilon']:.2f} reached (target {cfg['epsilon']}, delta {cfg['dp_delta']}, "
               f"noise multiplier {cfg['noise_multiplier']:.3f}, clip norm {cfg['max_grad_norm']})"
               if cfg["dp"] else "none (ordinary fine-tuning)")
    results = ""
    for sub in STUDENT_EVAL_DIRS:
        s = run / sub / "summary.json"
        if s.exists():
            r = json.loads(s.read_text())
            auc = "" if r.get("auc_vs_null") is None else f", AUC vs the null run {r['auc_vs_null']:.3f}"
            results += (f"- `{sub}/`: {r['n_scored']} answers scored, mean z {r['mean_z']:.2f}, "
                        f"detected (z > {r['z_threshold']:g}) {r['detection_rate']:.1%}{auc}\n")
    results = results or "- not scored yet (no eval/summary.json)\n"
    return f"""---
base_model: {cfg['model']}
library_name: peft
---

# {run.name}

Student from the dp-radioactivity project (CS684): a LoRA adapter for `{cfg['model']}`, fine-tuned on teacher answers.

- Teacher data: `{cfg['data']}` (revision `{cfg.get('data_revision')}`), {cfg['n_examples']} examples
- Teacher: `{t['model']}`, KGW watermark delta={t['delta']}, gamma={t['gamma']} (key in config.json)
- Privacy: {privacy}
- Training: {cfg['epochs']} epochs = {cfg['total_steps']} steps, expected batch {cfg['batch_size']}, lr {cfg['lr']},
  LoRA r={cfg['lora_r']} alpha={cfg['lora_alpha']}, seed {cfg['seed']}
- Code commit: `{cfg.get('git_commit', 'unknown')}`

Watermark detection on the held-out ELI5 questions (`eval/` = this student, `eval_base/` = the untrained student):

{results}
Load: `PeftModel.from_pretrained(AutoModelForCausalLM.from_pretrained("{cfg['model']}"), "{repo}", subfolder="adapter")`.
`config.json` has every training setting; `eval/generations.jsonl` has the student's answers in the teacher's row format.
"""


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run_dir")
    p.add_argument("--repo", required=True, help="e.g. cs684-team09/eli5-1.7b-kgw-delta2 (teacher run), "
                                                 "cs684-team09/student-d2-eps3 (student run)")
    p.add_argument("--public", action="store_true", help="make a new repo public (default: private)")
    p.add_argument("--partial", action="store_true", help="allow a run that isn't finished (no DONE marker)")
    p.add_argument("--retries-only", action="store_true",
                   help="teacher run: upload only the re-asked answers and lists (retries_r*.jsonl, retry_ids_round*.json), "
                        "so a stale local generations.jsonl or train.jsonl can't overwrite newer ones")
    args = p.parse_args()

    run = Path(args.run_dir)
    if args.retries_only:
        paths = sorted(f.name for g in RETRY_GLOBS for f in run.glob(g))
        api = HfApi()
        print(f"logged in as {api.whoami()['name']}")
        url = api.create_repo(args.repo, repo_type="dataset", private=not args.public, exist_ok=True)
        if paths:
            api.create_commit(args.repo, operations=[CommitOperationAdd(path_in_repo=f, path_or_fileobj=str(run / f))
                                                     for f in paths],
                              repo_type="dataset", commit_message=f"Re-asked answers from {run.name}")
        print(f"uploaded {paths} to {url}")
        return
    done = (run / "DONE").exists()
    if not done and not args.partial:
        raise SystemExit(f"{run} has no DONE marker, the run isn't finished (use --partial to upload anyway)")
    cfg = json.loads((run / "config.json").read_text())
    if "teacher" in cfg:  # a student run: train.py's config.json
        if not done:
            raise SystemExit(f"{run} has no DONE marker: a student run can only be uploaded once training is finished")
        repo_type = "model"
        done_info = json.loads((run / "DONE").read_text())
        paths = (["config.json", "DONE"] + [f"adapter/{f.name}" for f in sorted((run / "adapter").iterdir())]
                 + [f"{d}/{f}" for d in STUDENT_EVAL_DIRS for f in STUDENT_EVAL_FILES if (run / d / f).exists()])
        status = f"finished, {done_info['steps']} steps"
        readme = student_card(run, cfg, done_info, args.repo)
    else:
        repo_type = "dataset"
        with open(run / "generations.jsonl") as f:
            n = sum(1 for line in f if line.endswith("\n"))
        status = (f"finished, {n} answers" if done else
                  f"in progress, {n} of {cfg['n_prompts']} answers (updated after every ~1.5 h job; "
                  "answers are appended in question order, earlier ones never change)")
        paths = [f for f in FILES if (run / f).exists()] + sorted(f.name for g in RETRY_GLOBS for f in run.glob(g))
        readme = card(run, cfg, status)

    api = HfApi()
    print(f"logged in as {api.whoami()['name']}")
    url = api.create_repo(args.repo, repo_type=repo_type, private=not args.public, exist_ok=True)
    ops = [CommitOperationAdd(path_in_repo=f, path_or_fileobj=str(run / f)) for f in paths]
    ops.append(CommitOperationAdd(path_in_repo="README.md", path_or_fileobj=readme.encode()))
    api.create_commit(args.repo, operations=ops, repo_type=repo_type, commit_message=f"Upload {run.name}")
    print(f"uploaded {[op.path_in_repo for op in ops]} to {url} ({status})")


if __name__ == "__main__":
    main()
