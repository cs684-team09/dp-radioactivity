"""Upload a finished run folder to a Hugging Face dataset repo (private unless --public).

Needs a token with write access: run `hf auth login` once on the machine you upload from (or set HF_TOKEN).
Run it where there is internet (the Cook login node or the laptop), not inside a job.
Re-running updates the repo. Load the answers with `datasets.load_dataset(repo)`.
"""
import argparse
import json
from pathlib import Path

from huggingface_hub import CommitOperationAdd, HfApi

FILES = ["generations.jsonl", "config.json", "scores.jsonl", "summary.json"]


def card(run, cfg):
    """Dataset card. The `configs` header makes load_dataset read only generations.jsonl."""
    watermark = (f"KGW watermark, delta={cfg['delta']}, gamma={cfg['gamma']} (key in config.json)"
                 if cfg["delta"] else "none (delta=0, unwatermarked baseline)")
    return f"""---
configs:
- config_name: default
  data_files: generations.jsonl
---

# {run.name}

Teacher answers from the dp-radioactivity project (CS684).

- Teacher: `{cfg['model']}`
- Prompts: {cfg['n_prompts']} random rows of `{cfg['dataset']}` (seed {cfg['seed']})
- Watermark: {watermark}
- Sampling: temperature {cfg['temperature']}, top-p {cfg['top_p']}, max {cfg['max_new_tokens']} new tokens
- Code commit: `{cfg.get('git_commit', 'unknown')}`

Each line of `generations.jsonl`: `id` (dataset row index), `prompt`, `response`, `token_ids`
(SmolLM2 token ids, EOS stripped), `n_tokens`, `finished` (false if cut at the token limit).
`config.json` has every setting; `scores.jsonl` / `summary.json` are detection results, if present.
"""


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run_dir")
    p.add_argument("--repo", required=True, help="e.g. sraghunathan21/SmolLM2-1.7B-Instruct-kgw-delta0")
    p.add_argument("--public", action="store_true", help="make a new repo public (default: private)")
    args = p.parse_args()

    run = Path(args.run_dir)
    if not (run / "DONE").exists():
        raise SystemExit(f"{run} has no DONE marker, the run isn't finished")
    cfg = json.loads((run / "config.json").read_text())

    api = HfApi()
    print(f"logged in as {api.whoami()['name']}")
    url = api.create_repo(args.repo, repo_type="dataset", private=not args.public, exist_ok=True)
    ops = [CommitOperationAdd(path_in_repo=f, path_or_fileobj=str(run / f)) for f in FILES if (run / f).exists()]
    ops.append(CommitOperationAdd(path_in_repo="README.md", path_or_fileobj=card(run, cfg).encode()))
    api.create_commit(args.repo, operations=ops, repo_type="dataset", commit_message=f"Upload {run.name}")
    print(f"uploaded {[op.path_in_repo for op in ops]} to {url}")


if __name__ == "__main__":
    main()
