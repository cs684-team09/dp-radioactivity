"""Private, completed experiment archives. No training, torch loading, or inference.

Called by upload.py --experiment. Checkpoints are copied/hashed as opaque files;
never unpickle recovery data to publish it. A temporary disk snapshot keeps large
checkpoint files out of Python memory and protects the commit from live writers.
"""
import csv
import hashlib
import json
import re
import shutil
import tempfile
from contextlib import ExitStack, contextmanager
from pathlib import Path

from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download

from experiments import canonical_hash
from pipeline import atomic_json, evaluation_complete, load_worklist, locked, read_json, training_complete
from upload import upload_plan


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def locate_worklist(root, worklist=None):
    root = Path(root).resolve()
    paths = [Path(worklist).resolve()] if worklist else list((root / "workers").glob("*/worklist.json"))
    if len(paths) != 1:
        raise ValueError("select exactly one completed assignment with --work-list")
    path = paths[0]
    # Completed archives may be published after a code update. Still validate
    # the frozen record, owner, and scientific identities; never resume old code.
    work = load_worklist(path, check_code=False)
    if Path(work["runs_root"]).resolve() != root or path != root / "workers" / work["assignment_hash"] / "worklist.json":
        raise ValueError("work list does not belong to this runs root/assignment")
    if work.get("num_shards", 1) != 1 or work.get("shard_index", 0) != 0:
        raise ValueError("a complete experiment archive requires an unsharded assignment")
    return root, path, work


@contextmanager
def experiment_snapshot(root, worklist, work, repo):
    """Validate a complete assignment and yield a disk-backed publication allowlist."""
    worker = worklist.parent
    with ExitStack() as locks:
        locks.enter_context(locked(worker / ".worker.lock"))
        runs = []
        for entry in work["entries"]:
            name = entry["run_id"]
            if Path(name).name != name or name.startswith("."):
                raise ValueError("invalid run directory name")
            run = root / name
            if not run.is_dir() or run.is_symlink():
                raise ValueError(f"missing or linked run directory: {run}")
            locks.enter_context(locked(run / ".pipeline.lock"))
            runs.append((entry, run))
        # Acquire all writer locks before reading any run or shared base output.
        # stopped_writers is per-run; shared base locks must only be taken once.
        seen_base = set()
        for _, run in runs:
            for name in (".evaluation.lock", ".lock"):
                locks.enter_context(locked(run / name))
            for record in read_json(run / "evaluation_index.json", {}).get("evaluations", []):
                directory = Path(record["generation_dir"])
                directory = directory if directory.is_absolute() else run / directory
                if not directory.resolve().is_relative_to(root):
                    raise ValueError("experiment generation directories must live under the runs root")
                for name in (".lock", ".analysis.lock"):
                    path = directory.resolve() / name
                    if path not in seen_base:
                        locks.enter_context(locked(path))
                        seen_base.add(path)
        state = read_json(worker / "status.json", {})
        terminal = {"compute_complete", "fully_complete", "upload_pending"}
        if state.get("state") not in terminal:
            raise ValueError("worker is not complete; inspect status before publishing")
        for entry, run in runs:
            if state.get("runs", {}).get(entry["training_hash"], {}).get("state") not in terminal:
                raise ValueError(f"run is not compute-complete: {run.name}")
            if not training_complete(run, entry):
                raise ValueError(f"training is incomplete: {run.name}")
            targets = {e["target"] for e in read_json(run / "evaluation_index.json", {}).get("evaluations", [])}
            expected = {"base", "final"} | {f"epoch-{epoch:g}" for epoch in entry["snapshot_epochs"]}
            if not expected <= targets:
                raise ValueError(f"missing checkpoint evaluations: {run.name}: {expected - targets}")
            for plan in entry["plans"]:
                if not evaluation_complete(run, plan, entry["snapshot_epochs"]):
                    raise ValueError(f"evaluation does not match the frozen experiment plan: {run.name}")
        summary = worker / "summary.csv"
        if not summary.is_file():
            raise ValueError("aggregate summary.csv is missing; finish aggregation before publishing")
        with summary.open() as handle:
            records = list(csv.DictReader(handle))
        if not records or any(r.get("record_type") in {"failed", "missing"} for r in records):
            raise ValueError("aggregate summary contains missing/failed results")
        with tempfile.TemporaryDirectory(prefix=".experiment-upload-", dir=worker) as temporary:
            stage = Path(temporary)
            files = {}
            hashes = {}

            def add(name, source=None, data=None):
                target = stage / name
                if not target.resolve().is_relative_to(stage) or Path(name).is_absolute():
                    raise ValueError("archive destination escapes staging directory")
                if source is not None and Path(source).is_symlink():
                    raise ValueError(f"refusing symlink artifact: {source}")
                digest = sha256(source) if source is not None else hashlib.sha256(data).hexdigest()
                if name in files:
                    if hashes[name] != digest:
                        raise ValueError(f"conflicting shared archive artifact: {name}")
                    return
                target.parent.mkdir(parents=True, exist_ok=True)
                if source is not None:
                    shutil.copyfile(source, target)
                    if sha256(target) != digest:
                        raise ValueError(f"artifact changed while copying: {source}")
                else:
                    target.write_bytes(data)
                files[name], hashes[name] = target, digest

            def document(name, value):
                add(name, data=(json.dumps(value, indent=2, allow_nan=False) + "\n").encode())

            for entry, run in runs:
                _, artifacts = upload_plan(run, repo)
                index = json.loads(artifacts["evaluation_index.json"])
                for name, data in artifacts.items():
                    if name == "evaluation_index.json":
                        continue
                    if name.startswith("evaluations/base/"):
                        destination = "base-evaluations/" + name.removeprefix("evaluations/base/")
                    else:
                        destination = run.name + "/" + name
                    if name == "README.md":
                        data = data.replace(b'subfolder="adapter"', f'subfolder="{run.name}/adapter"'.encode())
                    add(destination, data=data)
                for record in index["evaluations"]:
                    if record["target"] == "base":
                        for key in ("generation_dir", "summary_path"):
                            record[key] = "../base-evaluations/" + record[key].removeprefix("evaluations/base/")
                document(run.name + "/evaluation_index.json", index)
                # Explicit recovery files, never arbitrary *.pt files or temp files.
                for name in ("ckpt.pt", "ckpt_prev.pt", "checkpoint_info.json"):
                    if (run / name).is_file():
                        add(run.name + "/" + name, source=run / name)
                # upload_plan already validates every evaluated epoch adapter.
                del artifacts
            prefix = "workers/" + work["assignment_hash"] + "/"
            for name in ("worklist.json", "inputs.json", "submission.json", "continuations.json", "summary.csv"):
                if (worker / name).is_file():
                    add(prefix + name, source=worker / name)
            for pattern in ("slurm-*.out", "manifests/*.json"):
                for path in sorted(worker.glob(pattern)):
                    add(prefix + str(path.relative_to(worker)), source=path)
            # Publication receipts/status must not recursively alter their own content hash.
            archived_state = {k: v for k, v in state.items()
                              if k not in {"publication", "pending_uploads", "last_error", "experiment_upload", "updated_at"}}
            archived_state["state"] = "compute_complete"
            archived_state["summary_path"] = "summary.csv"
            for item in archived_state.get("runs", {}).values():
                item.update(state="compute_complete")
                for key in ("publication", "pending_uploads", "last_error"):
                    item.pop(key, None)
            document(prefix + "status.json", archived_state)
            add("summary.csv", source=summary)
            add("README.md", data=(
                "# Complete experiment archive\n\n"
                f"Assignment: `{work['assignment_hash']}`. Training runs: {len(runs)}.\n\n"
                "Each run folder contains its LoRA adapters, recovery checkpoints, metrics, and evaluations. "
                "Load an adapter with its pinned base model and `subfolder=\"<run-id>/adapter\"`. "
                "Recovery checkpoints include optimizer/RNG/privacy-accountant state; they are not standalone full models.\n\n"
                "`summary.csv` combines evaluation results. `base-evaluations/` stores shared base-model outputs. "
                "Evaluation indexes use relative paths. Other recorded absolute source paths are provenance, "
                "not a portable resume command. Restore input caches and matching code before resuming training.\n\n"
                "Capability scoring is unconfigured. Complete collection does not mean a watermark was detected. "
                "The worker status is a compute-completion snapshot; live Slurm logs may have a final tail only on Cook.\n"
            ).encode())
            manifest = {"schema_version": 1, "assignment_hash": work["assignment_hash"],
                        "state": "complete", "run_ids": [run.name for _, run in runs],
                        "files": dict(sorted(hashes.items()))}
            fingerprint = canonical_hash(manifest)
            document("experiment_manifest.json", manifest)
            yield files, fingerprint


def upload_experiment(root, repo, *, worklist=None, dry_run=False):
    if not re.fullmatch(r"[\w.-]+/[\w.-]+", repo):
        raise ValueError("repo must be namespace/repository")
    root, worklist, work = locate_worklist(root, worklist)
    worker = worklist.parent
    with experiment_snapshot(root, worklist, work, repo) as (files, fingerprint):
        print(f"private model repo {repo}: {len(files)} files, including available recovery checkpoints")
        for name in sorted(files):
            print("  " + name)
        if dry_run:
            return sorted(files)
        api = HfApi()
        api.create_repo(repo, repo_type="model", private=True, exist_ok=True)
        info = api.repo_info(repo, repo_type="model")
        if not info.private:
            raise ValueError("experiment destination must be private")
        remote_files = set(api.list_repo_files(repo, repo_type="model", revision=info.sha))
        if "experiment_manifest.json" in remote_files:
            path = hf_hub_download(repo, "experiment_manifest.json", repo_type="model", revision=info.sha)
            remote = read_json(path)
            if remote.get("assignment_hash") != work["assignment_hash"]:
                raise ValueError("destination belongs to a different experiment assignment; choose a new repo")
        elif remote_files - {".gitattributes"}:
            raise ValueError("destination is not an empty experiment repo; choose a new repo")
        receipt_path = worker / "experiment_upload_receipt.json"
        previous = read_json(receipt_path, {})
        if (previous.get("repo") == repo and previous.get("artifact_hash") == fingerprint
                and previous.get("commit_oid") == info.sha):
            receipt = previous
            print("unchanged experiment already uploaded")
        else:
            commit = api.create_commit(repo, repo_type="model", parent_commit=info.sha,
                                       operations=[CommitOperationAdd(path_in_repo=name, path_or_fileobj=str(path))
                                                   for name, path in sorted(files.items())],
                                       commit_message="Upload complete experiment including recovery checkpoints")
            receipt = {"repo": repo, "repo_type": "model", "private": True,
                       "assignment_hash": work["assignment_hash"], "artifact_hash": fingerprint,
                       "commit_oid": commit.oid, "commit_url": commit.commit_url}
            atomic_json(receipt_path, receipt)
        state = read_json(worker / "status.json", {})
        state.update(state="fully_complete", experiment_upload=receipt, last_error=None, pending_uploads=[])
        for item in state.get("runs", {}).values():
            item.update(state="fully_complete", publication=repo, pending_uploads=[], last_error=None)
        atomic_json(worker / "status.json", state)
        print(f"Experiment uploaded: {receipt['commit_url']}")
        return receipt
