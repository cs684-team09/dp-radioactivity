"""Upload a finished run folder to a Hugging Face dataset repo (private unless --public).

Needs a token with write access: run `hf auth login` once on the machine you upload from (or set HF_TOKEN).
Run it where there is internet (the Cook login node or the laptop), not inside a job.
Re-running updates the repo. Load the answers with `datasets.load_dataset(repo)`.
--partial uploads a run that is still generating (teacher/generate.sbatch does this at the end of every job).
"""
import argparse
import json
from pathlib import Path

from huggingface_hub import CommitOperationAdd, HfApi

FILES = ["generations.jsonl", "train.jsonl", "config.json", "filter_log.json", "scores.jsonl", "summary.json"]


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
"""


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run_dir")
    p.add_argument("--repo", required=True, help="e.g. sraghunathan21/SmolLM2-1.7B-Instruct-kgw-delta0")
    p.add_argument("--public", action="store_true", help="make a new repo public (default: private)")
    p.add_argument("--partial", action="store_true", help="allow a run that isn't finished (no DONE marker)")
    args = p.parse_args()

    run = Path(args.run_dir)
    done = (run / "DONE").exists()
    if not done and not args.partial:
        raise SystemExit(f"{run} has no DONE marker, the run isn't finished (use --partial to upload anyway)")
    cfg = json.loads((run / "config.json").read_text())
    with open(run / "generations.jsonl") as f:
        n = sum(1 for line in f if line.endswith("\n"))
    status = (f"finished, {n} answers" if done else
              f"in progress, {n} of {cfg['n_prompts']} answers (updated after every ~1.5 h job; "
              "answers are appended in question order, earlier ones never change)")

    api = HfApi()
    print(f"logged in as {api.whoami()['name']}")
    url = api.create_repo(args.repo, repo_type="dataset", private=not args.public, exist_ok=True)
    ops = [CommitOperationAdd(path_in_repo=f, path_or_fileobj=str(run / f)) for f in FILES if (run / f).exists()]
    ops.append(CommitOperationAdd(path_in_repo="README.md", path_or_fileobj=card(run, cfg, status).encode()))
    api.create_commit(args.repo, operations=ops, repo_type="dataset", commit_message=f"Upload {run.name}")
    print(f"uploaded {[op.path_in_repo for op in ops]} to {url} ({status})")


if __name__ == "__main__":
    main()
