"""Upload a finished run folder to a Hugging Face repo (private unless --public).

Needs a token with write access: run `hf auth login` once on the machine you upload from (or set HF_TOKEN).
Run it where there is internet; configuration publication may run inside a Cook worker.
Re-running skips unchanged artifacts when the recorded commit is still the remote head.
A teacher run (teacher/generate.py) goes to a dataset repo; load the answers with `datasets.load_dataset(repo)`.
--partial uploads a run that is still generating (teacher/generate.sbatch does this at the end of every job).
A student run (student/train.py, recognised by the teacher entry in its config.json) goes to a model repo:
the adapter, evaluated snapshots, and completed collections listed in evaluation_index.json.
In single-run mode, rolling recovery checkpoints are excluded. Use --dry-run to inspect the allowlist. Load with
`PeftModel.from_pretrained(base_model, repo, subfolder="adapter")`.
For one complete private experiment repo, use <runs-root> --experiment, optionally
--work-list <frozen-worklist>. This includes recovery checkpoints and summary.csv.
"""
import argparse
import json
import fcntl
import hashlib
import signal
from contextlib import ExitStack, contextmanager
from pathlib import Path

from huggingface_hub import CommitOperationAdd, HfApi
from experiments import canonical_hash
from hf_data import complete_generations, verify_adapter

FILES = ["generations.jsonl", "train.jsonl", "config.json", "filter_log.json", "scores.jsonl", "summary.json",
         "mixture_manifest.json", "DONE"]
# Re-asking (teacher/generate.py --retry-ids): the new answers, and the lists of questions that were re-asked.
RETRY_GLOBS = ["retries_r*.jsonl", "retry_ids_round*.json"]


def card(run, cfg, status):
    """Dataset card. The `configs` header makes load_dataset read generations.jsonl (all answers) by default,
    and train.jsonl (filtered, see teacher/filter.py) as the "train" config if it exists."""
    if cfg.get("kind") == "mixture":
        mixture = cfg["mixture"]
        return f"""---
configs:
- config_name: default
  data_files: train.jsonl
- config_name: train
  data_files: train.jsonl
---

# {run.name}

Matched clean/watermarked distillation data from dp-radioactivity.

- Examples: {mixture['size']}
- Requested watermarked fraction: {mixture['requested_fraction']}
- Actual watermarked fraction: {mixture['actual_fraction']} ({mixture['watermarked_count']} answers)
- Selection seed: {mixture['seed']}
- Status: {status}

`mixture_manifest.json` records pinned source references, content digests, exclusions, and rounding.
Each training row records its source label, source row index, and source row digest.
`config.json` describes the detector's target watermark; it is not a claim that every row is watermarked.
"""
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
    privacy = (f"Private AdamW, accounted epsilon {done['epsilon']:.2f} (target {cfg['epsilon']}, delta {cfg['dp_delta']}, "
               f"noise multiplier {cfg['noise_multiplier']:.3f}, clip norm {cfg['max_grad_norm']})"
               if cfg["dp"] else f"none (non-private {cfg.get('mode', 'standard')} training)")
    results = ("See `evaluation_index.json` and the referenced per-evaluation summaries.\n"
               "Capability evaluator: unconfigured. Reference NLL and answer diagnostics do not establish retained capability.\n"
               "Question-order sensitivity and training-seed variability are reported separately; budgets are correlated.")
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

Watermark detection on held-out questions (base, selected snapshots, and final adapters):

{results}
Load: `PeftModel.from_pretrained(AutoModelForCausalLM.from_pretrained("{cfg['model']}"), "{repo}", subfolder="adapter")`.
`config.json` records training settings and pinned input provenance. Published generation collections contain full answers.
"""


def upload_plan(run, repo, partial=False, retries_only=False):
    """Explicit, validated allowlist. Values are frozen bytes, never live writer files."""
    run = Path(run).resolve()
    cfg = json.loads((run / "config.json").read_text())
    done = (run / "DONE").is_file()
    if not done and ("teacher" in cfg or not partial) and not retries_only:
        raise ValueError("run is incomplete; --partial is supported only for teacher datasets")
    files = {}
    def add(file, destination=None):
        file = Path(file)
        files[destination or str(file.relative_to(run))] = file.read_bytes()
    if "teacher" not in cfg:
        retries = sorted(f for g in RETRY_GLOBS for f in run.glob(g))
        # --retries-only: just the re-asked answers and lists, so a stale local generations.jsonl or train.jsonl
        # can't overwrite newer ones on the Hub (teacher/generate.sbatch uses it after a re-asking job).
        for name in ([] if retries_only else FILES):
            if (run / name).is_file():
                add(run / name)
        for f in retries:
            add(f)
        # Preserve the existing partial-teacher workflow, but never upload a torn line.
        for name in ("generations.jsonl", "train.jsonl", "scores.jsonl", *(f.name for f in retries if f.suffix == ".jsonl")):
            if name in files and not files[name].endswith(b"\n"):
                if not (partial or retries_only):
                    raise ValueError(f"incomplete JSONL: {name}")
                files[name] = files[name].rsplit(b"\n", 1)[0] + b"\n" if b"\n" in files[name] else b""
            for line in files.get(name, b"").splitlines():
                json.loads(line)
        if not retries_only:
            files["README.md"] = card(run, cfg, "finished" if done else "partial, not complete").encode()
        return "dataset", files
    add(run / "config.json")
    add(run / "DONE")
    def adapter(folder):
        metadata, hashes = verify_adapter(folder)
        if metadata is None:
            raise ValueError(f"adapter has no completion metadata: {folder}")
        if any(metadata.get(k) != cfg.get(k) for k in ("training_hash", "execution_hash")):
            raise ValueError("adapter belongs to a different training run")
        for name in sorted(set(hashes) | {"metadata.json"} | ({"README.md"} if (folder / "README.md").exists() else set())):
            add(folder / name)
        return hashes
    final_hashes = adapter(run / "adapter")
    index = {"schema_version": 1, "evaluations": []}
    source_index = run / "evaluation_index.json"
    if source_index.exists():
        from aggregate import local_path
        for entry in json.loads(source_index.read_text())["evaluations"]:
            gen_dir = local_path(run, entry["generation_dir"])
            gen, rows = complete_generations(gen_dir)
            summary_file = local_path(run, entry["summary_path"])
            summary = json.loads(summary_file.read_text())
            if (summary.get("status") != "complete" or summary["evaluation_hash"] != entry["evaluation_hash"]
                    or canonical_hash(summary["evaluation_input"]) != entry["evaluation_hash"]
                    or summary["generation_hash"] != gen["generation_hash"]):
                raise ValueError("evaluation summary is inconsistent")
            # An analysis may use an earlier prefix of an extended collection.
            from detect import ordered_answers
            selected = ordered_answers(rows)[:summary["evidence"]["n_answers"]]
            if canonical_hash(selected) != summary["evaluation_input"]["selected_answers_sha256"]:
                raise ValueError("evaluation answers have changed")
            label = summary["checkpoint"]["label"]
            if (summary["checkpoint"]["checkpoint_hash"] != gen["target"]["checkpoint_hash"]
                    or gen["model"] != cfg["model"] or gen["model_revision"] != cfg["model_revision"]):
                raise ValueError("evaluation model identity differs from training")
            if "reading_mode" in entry:
                from reading_mode import validate_report
                validate_report(entry["reading_mode"], cfg, gen["target"]["checkpoint_hash"],
                                summary["evaluation_input"]["detector"])
            hashes = final_hashes
            if label not in {"base", "final"}:
                if Path(label).name != label or label.startswith("."):
                    raise ValueError("invalid snapshot label")
                hashes = adapter(run / "snapshots" / label)
            if label != "base" and (gen.get("training_hash") != cfg["training_hash"]
                                     or summary.get("training_hash") != cfg["training_hash"]
                                     or gen["target"]["adapter_files"] != hashes):
                raise ValueError("evaluation adapter differs from the published checkpoint")
            destination = f"evaluations/{label}/{gen['generation_hash']}"
            for name in ("config.json", "generations.jsonl", "DONE"):
                add(gen_dir / name, f"{destination}/{name}")
            summary_destination = f"{destination}/analyses/{entry['evaluation_hash']}/summary.json"
            add(summary_file, summary_destination)
            index["evaluations"].append({**entry, "generation_dir": destination, "summary_path": summary_destination})
        files["evaluation_index.json"] = (json.dumps(index, indent=2) + "\n").encode()
    if (run / "training_metrics.jsonl").exists():
        data = (run / "training_metrics.jsonl").read_bytes()
        if not data.endswith(b"\n"):
            raise ValueError("incomplete training metrics")
        for line in data.splitlines():
            json.loads(line)
        files["training_metrics.jsonl"] = data
    from hf_data import teacher_detection_result
    if teacher_detection_result(run, cfg) is not None:
        add(run / "teacher_detection.json")
    files["README.md"] = student_card(run, cfg, json.loads((run / "DONE").read_text()), repo).encode()
    return "model", files


@contextmanager
def stopped_writers(run):
    """Same advisory locks as training/evaluation/generation; fail instead of waiting."""
    run = Path(run).resolve()
    with ExitStack() as stack:
        def acquire(path):
            handle = stack.enter_context(path.open("a"))
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise ValueError(f"artifact writer is active: {path}")
        # Freeze the index before discovering external shared base directories.
        acquire(run / ".evaluation.lock")
        acquire(run / ".lock")
        paths = set()
        index = run / "evaluation_index.json"
        if index.exists():
            from aggregate import local_path
            for entry in json.loads(index.read_text())["evaluations"]:
                directory = local_path(run, entry["generation_dir"])
                paths.update({directory / ".lock", directory / ".analysis.lock"})
        for path in sorted(paths):
            acquire(path)
        yield


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run_dir", help="training run, or the students/runs root with --experiment")
    p.add_argument("--experiment", action="store_true", help="upload a complete frozen experiment to one private model repo, including recovery checkpoints")
    p.add_argument("--configuration", action="store_true", help="publish this completed configuration under students/<run-id> in one shared private experiment repo, including recovery checkpoints")
    p.add_argument("--work-list", help="frozen worklist.json; with --experiment, inferred only if exactly one exists")
    p.add_argument("--repo", required=True, help="e.g. cs684-team09/eli5-1.7b-kgw-delta2 (teacher run), "
                                                 "cs684-team09/student-d2-eps3 (student run)")
    p.add_argument("--public", action="store_true", help="make a new repo public (default: private)")
    p.add_argument("--partial", action="store_true", help="allow a run that isn't finished (no DONE marker)")
    p.add_argument("--retries-only", action="store_true",
                   help="teacher run: upload only the re-asked answers and lists (retries_r*.jsonl, retry_ids_round*.json), "
                        "so a stale local generations.jsonl or train.jsonl can't overwrite newer ones")
    p.add_argument("--dry-run", action="store_true", help="validate and list artifacts without network access")
    args = p.parse_args(argv)

    if args.configuration:
        if args.experiment or args.partial or args.public or args.work_list or args.retries_only:
            p.error("--configuration requires completed private student artifacts and cannot be combined with other upload modes")
        from study_results import upload_configuration
        def terminate_configuration(signum, frame):
            raise InterruptedError("configuration upload interrupted; retry the same command; local artifacts are preserved")
        previous = signal.signal(signal.SIGTERM, terminate_configuration)
        try:
            return upload_configuration(args.run_dir, args.repo, dry_run=args.dry_run)
        finally:
            signal.signal(signal.SIGTERM, previous)

    if args.experiment:
        if args.partial or args.public:
            p.error("experiment archives must be complete and private")
        from experiment_upload import upload_experiment
        def terminate(signum, frame):
            raise InterruptedError("experiment upload interrupted; retry the same command")
        previous = signal.signal(signal.SIGTERM, terminate)
        try:
            return upload_experiment(args.run_dir, args.repo, worklist=args.work_list, dry_run=args.dry_run)
        finally:
            signal.signal(signal.SIGTERM, previous)
    if args.work_list:
        p.error("--work-list requires --experiment")
    if args.retries_only and (args.experiment or "teacher" in json.loads((Path(args.run_dir) / "config.json").read_text())):
        p.error("--retries-only is for a teacher run (teacher/generate.py)")

    run = Path(args.run_dir)
    with stopped_writers(run):
        repo_type, files = upload_plan(run, args.repo, args.partial, args.retries_only)
        fingerprint = canonical_hash({k: hashlib.sha256(v).hexdigest() for k, v in sorted(files.items())})
        print(f"{repo_type} {args.repo}: {sorted(files)}")
        if args.dry_run:
            return files
        api = HfApi()
        api.create_repo(args.repo, repo_type=repo_type, private=not args.public, exist_ok=True)
        info = api.repo_info(args.repo, repo_type=repo_type)
        if not args.public and not info.private:
            raise ValueError("existing destination is public; select a private repo or explicitly use --public")
        receipt_path = run / "upload_receipt.json"
        if receipt_path.exists():
            previous = json.loads(receipt_path.read_text())
            if (previous.get("repo") == args.repo and previous.get("repo_type") == repo_type
                    and previous.get("artifact_hash") == fingerprint and previous.get("commit_oid") == info.sha):
                print("unchanged artifacts already uploaded")
                return previous
        commit = api.create_commit(args.repo, repo_type=repo_type,
                                   operations=[CommitOperationAdd(path_in_repo=k, path_or_fileobj=v) for k, v in sorted(files.items())],
                                   parent_commit=info.sha, commit_message=f"Upload completed artifacts: {run.name}")
        receipt = {"repo": args.repo, "repo_type": repo_type, "artifact_hash": fingerprint,
                   "commit_oid": commit.oid, "commit_url": commit.commit_url, "private": info.private,
                   "evaluation_hashes": [e["evaluation_hash"] for e in json.loads(files.get("evaluation_index.json", b'{"evaluations": []}'))["evaluations"]]}
        temp = receipt_path.with_suffix(".json.tmp")
        temp.write_text(json.dumps(receipt, indent=2) + "\n")
        temp.replace(receipt_path)
        return receipt


if __name__ == "__main__":
    main()
