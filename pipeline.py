"""One sequential worker over a frozen work list. Recovery artifacts stay in home storage."""
import argparse
import fcntl
import importlib.util
import getpass
import json
import os
import signal
import subprocess
import sys
import time
import shlex
from contextlib import contextmanager
from pathlib import Path

from experiments import canonical_hash
from hf_data import (ANSWER_FIELDS, check_disjoint, complete_generations, file_metadata, load_jsonl,
                     resolve_file, sibling, verify_adapter)

ROOT = Path(__file__).resolve().parent


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    with temp.open("w") as handle:
        json.dump(value, handle, indent=2, allow_nan=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    temp.replace(path)


def read_json(path, default=None):
    return json.loads(Path(path).read_text()) if Path(path).exists() else default


@contextmanager
def locked(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError(f"another worker/writer holds {path}")
        yield


@contextmanager
def report_errors(worker):
    """Called only after acquiring the worker lock; never overwrite a competing worker's status."""
    try:
        yield
    except Exception as exc:
        state = read_json(Path(worker) / "status.json", {"runs": {}})
        state.update(state="failed", last_error=str(exc), updated_at=time.time())
        atomic_json(Path(worker) / "status.json", state)
        raise


def code_files(root=ROOT):
    root = Path(root)
    paths = list(root.glob("*.py"))
    for folder in ("student", "teacher", "cluster"):
        paths.extend((root / folder).glob("*.py"))
        paths.extend((root / folder).glob("*.sbatch"))
    return {str(p.relative_to(root)): file_metadata({"path": str(p)}, p)["sha256"] for p in sorted(paths)}


def load_worklist(path, check_code=True):
    work = read_json(path)
    if not work or canonical_hash({k: v for k, v in work.items() if k != "worklist_hash"}) != work.get("worklist_hash"):
        raise ValueError("frozen work list is missing or modified")
    if work.get("owner") != getpass.getuser():
        raise ValueError("frozen work list belongs to another account; create that person's own assignment")
    if check_code and code_files(work["repo_root"]) != work["code_files"]:
        raise ValueError("worker code changed since submission; restore the submitted code before resuming")
    for entry in work["entries"]:
        for plan in entry["plans"]:
            for name in ("training", "generation", "detection"):
                if canonical_hash(plan[name]) != plan[name + "_hash"]:
                    raise ValueError(f"invalid frozen {name} identity")
    return work


def preparations(work):
    """Deduplicate shared preparation across training configurations and recipes."""
    result = {}
    for entry in work["entries"]:
        for plan in entry["plans"]:
            if plan.get("preparation"):
                digest = canonical_hash(plan["preparation"])
                if plan["training"].get("preparation_hash") != digest:
                    raise ValueError("training identity differs from its preparation manifest")
                result[digest] = plan["preparation"]
    return result


def check_cache_presence(entries, *, persistent=False):
    """Login-safe metadata/stat checks. Full corpus validation belongs to the worker."""
    missing = [p for p in ("torch", "transformers", "peft", "opacus", "scipy", "huggingface_hub", "tokenizers")
               if importlib.util.find_spec(p) is None]
    if missing:
        raise ValueError(f"missing packages in current module/venv: {', '.join(missing)}")
    refs, models = {}, {}
    for entry in entries:
        for plan in entry["plans"]:
            for model in (plan["training"]["model"], plan["training"]["teacher"]):
                models[canonical_hash(model)] = model
            if plan.get("preparation"):
                if persistent and not Path(plan["preparation"]["output_dir"]).resolve().is_relative_to(Path.home().resolve()):
                    raise ValueError("prepared inputs must live in persistent home storage")
                values = [source[k] for source in plan["preparation"]["sources"].values() for k in ("data", "config")]
            else:
                if not plan.get("validation"):
                    raise ValueError("every plan needs a disjoint clean validation reference")
                values = [plan["training"]["data"], sibling(plan["training"]["data"], "config.json"),
                          plan["validation"], plan["generation"]["prompts"]]
            for ref in values:
                refs[canonical_hash(ref)] = ref
    for ref in refs.values():
        path = resolve_file(ref, offline=True)
        if persistent and not path.resolve().is_relative_to(Path.home().resolve()):
            raise ValueError(f"input cache must live in persistent home storage: {path}")
    for model in models.values():
        if Path(model["repo_id"]).is_dir():
            folder = Path(model["repo_id"])
        else:
            from huggingface_hub import snapshot_download
            folder = Path(snapshot_download(model["repo_id"], revision=model["revision"], local_files_only=True))
        if persistent and not folder.resolve().is_relative_to(Path.home().resolve()):
            raise ValueError(f"model cache must live in persistent home storage: {folder}")
        if any(not (folder / n).is_file() for n in ("config.json", "tokenizer.json", "tokenizer_config.json")):
            raise ValueError(f"missing cached model/tokenizer metadata: {model}")
        weights = [folder / n for n in ("model.safetensors", "pytorch_model.bin") if (folder / n).is_file()]
        for name in ("model.safetensors.index.json", "pytorch_model.bin.index.json"):
            if (folder / name).is_file():
                weights.extend(folder / n for n in set(read_json(folder / name)["weight_map"].values()))
        if not weights or any(not p.is_file() for p in weights):
            raise ValueError(f"missing cached model weights/shards: {model}")


def cached_inputs(entries, *, check_packages=True, persistent=False):
    """Cache-only checks; never instantiate models or download on the login node."""
    if check_packages:
        missing = [p for p in ("torch", "transformers", "peft", "opacus", "scipy", "huggingface_hub", "tokenizers")
                   if importlib.util.find_spec(p) is None]
        if missing:
            raise ValueError(f"missing packages in current module/venv: {', '.join(missing)}")
    models, refs = {}, {}
    for entry in entries:
        for plan in entry["plans"]:
            if not plan.get("validation"):
                raise ValueError("every plan needs disjoint clean validation references")
            for model in (plan["training"]["model"], plan["training"]["teacher"]):
                models[canonical_hash(model)] = model
            for ref in (plan["training"]["data"], sibling(plan["training"]["data"], "config.json"),
                        plan["validation"], plan["generation"]["prompts"]):
                refs[canonical_hash(ref)] = ref
    result = []
    for ref in refs.values():
        path = resolve_file(ref, offline=True)
        if persistent and not path.resolve().is_relative_to(Path.home().resolve()):
            raise ValueError(f"input cache must live in persistent home storage: {path}")
        result.append(file_metadata(ref, path))
    from watermarks import from_run_config
    for entry in entries:
        for plan in entry["plans"]:
            data_ref = plan["training"]["data"]
            rows, metadata = load_jsonl(data_ref, ANSWER_FIELDS, offline=True)
            val, _ = load_jsonl(plan["validation"], ("question_id", "question", "answer"), offline=True)
            prompts, prompt_source = load_jsonl(plan["generation"]["prompts"], offline=True)
            check_disjoint({"training": rows, "validation": val, "evaluation": prompts})
            for expected, actual in ((plan["training"].get("data_sha256"), metadata["sha256"]),
                                     (plan["generation"].get("prompts_sha256"), prompt_source["sha256"])):
                if expected and expected != actual:
                    raise ValueError("local input changed after recipe expansion")
            teacher = read_json(resolve_file(sibling(data_ref, "config.json"), offline=True))
            if from_run_config(teacher) != plan["detection"]["watermark"] or teacher["model"] != plan["training"]["teacher"]["repo_id"]:
                raise ValueError("recipe teacher/watermark metadata differs from pinned data config")
            if plan["training"]["batch_size"] > len(rows):
                raise ValueError("training batch size exceeds available examples")
            import math
            milestones = [math.ceil(e * len(rows) / plan["training"]["batch_size"]) for e in entry["snapshot_epochs"]]
            if len(set(milestones)) != len(milestones):
                raise ValueError("combined snapshot epochs round to the same training step")
    for model in models.values():
        if Path(model["repo_id"]).is_dir():
            folder = Path(model["repo_id"])
            result.extend(file_metadata({"path": str(p.resolve())}, p) for p in sorted(folder.rglob("*")) if p.is_file())
        else:
            from huggingface_hub import snapshot_download
            folder = Path(snapshot_download(model["repo_id"], revision=model["revision"], local_files_only=True))
        if persistent and not folder.resolve().is_relative_to(Path.home().resolve()):
            raise ValueError(f"model cache must live in persistent home storage: {folder}")
        for name in ("config.json", "tokenizer_config.json", "tokenizer.json"):
            if not (folder / name).is_file():
                raise ValueError(f"cache missing {model}: {name}; download exact revision on login node")
        weights = [folder / name for name in ("model.safetensors", "pytorch_model.bin") if (folder / name).is_file()]
        for name in ("model.safetensors.index.json", "pytorch_model.bin.index.json"):
            if (folder / name).exists():
                weights.extend(folder / p for p in set(read_json(folder / name)["weight_map"].values()))
        if not weights or any(not p.is_file() for p in weights):
            raise ValueError(f"missing cached model weights/shards: {model}")
    return sorted(result, key=lambda r: canonical_hash(r["reference"]))


def training_complete(run, entry):
    run = Path(run)
    if not (run / "DONE").exists():
        return False
    cfg, done = read_json(run / "config.json"), read_json(run / "DONE")
    if cfg["training_hash"] != entry["training_hash"] or done["training_hash"] != entry["training_hash"]:
        raise ValueError("training DONE belongs to a different configuration")
    if done["steps"] != cfg["total_steps"]:
        raise ValueError("training DONE has a different final step")
    if canonical_hash(cfg["scientific_config"]) != cfg["execution_hash"]:
        raise ValueError("training execution configuration is modified")
    # Match the trainer's exact epoch-to-step formula.
    import math
    labels = {math.ceil(e * cfg["n_examples"] / cfg["batch_size"]): f"epoch-{e:g}"
              for e in sorted(entry["snapshot_epochs"])}
    for folder in [run / "adapter"] + [run / "snapshots" / label for label in labels.values()]:
        meta, _ = verify_adapter(folder)
        if (meta is None or meta["training_hash"] != entry["training_hash"]
                or meta["execution_hash"] != cfg["execution_hash"]):
            raise ValueError("checkpoint completion metadata is inconsistent")
        if cfg["mode"] == "dp" and (not meta["privacy_accounted"] or meta["epsilon"] is None):
            raise ValueError("DP snapshot lacks accounted epsilon")
        if folder.name == "adapter" and (meta["step"] != done["steps"] or meta["epsilon"] != done["epsilon"]):
            raise ValueError("final adapter step/epsilon differs from DONE")
    return True


def evaluation_complete(run, plan, snapshot_epochs):
    """Validate exactly the requested protocol, not merely the presence of an index."""
    run = Path(run)
    index = read_json(run / "evaluation_index.json", {"evaluations": []})
    cfg = read_json(run / "config.json", {})
    if not cfg:
        return False
    import math
    labels = {math.ceil(e * cfg["n_examples"] / cfg["batch_size"]): f"epoch-{e:g}"
              for e in sorted(snapshot_epochs)}
    targets = {"base", "final", *labels.values()}
    wanted_sampling = {k: plan["generation"][k] for k in ("temperature", "top_p", "max_new_tokens", "batch_size", "seed")}
    found = set()
    for record in index["evaluations"]:
        if record["target"] not in targets:
            continue
        summary_path = Path(record["summary_path"])
        summary_path = summary_path if summary_path.is_absolute() else run / summary_path
        summary = read_json(summary_path)
        if not summary or summary.get("status") != "complete":
            continue
        analysis = summary["evaluation_input"]
        detector = analysis["detector"]
        desired = {"threshold" if k == "z_threshold" else k: v for k, v in plan["detection"].items()
                   if k not in {"generation_hash"}}
        if any(detector.get(k) != v for k, v in desired.items()) or detector.get("order_seeds") != [0, 1, 2, 3, 4]:
            continue
        if plan.get("reading_prompts"):
            from reading_mode import validate_report
            if "reading_mode" not in record:
                continue
            try:
                validate_report(record["reading_mode"], cfg, summary["checkpoint"]["checkpoint_hash"],
                                detector, plan["reading_prompts"])
            except ValueError:
                continue
        directory = Path(record["generation_dir"])
        directory = directory if directory.is_absolute() else run / directory
        if not (directory / "DONE").is_file():
            continue  # A compatible extension may have invalidated its old seal before interruption.
        gen, rows = complete_generations(directory)
        protocol = gen["generation_input"]
        if protocol["model"]["repo_id"] != cfg["model"] or protocol["model"]["revision"] != cfg["model_revision"]:
            continue
        if record["target"] != "base":
            folder = run / "adapter" if record["target"] == "final" else run / "snapshots" / record["target"]
            _, hashes = verify_adapter(folder)
            if canonical_hash({"model": protocol["model"], "adapter_files": hashes}) != protocol["checkpoint_hash"]:
                continue
        if (protocol["sampling"] != wanted_sampling or protocol["prompts_source"]["reference"] != plan["generation"]["prompts"]
                or summary["utility"]["reference_source"]["reference"] != plan["validation"]):
            continue
        if (canonical_hash(analysis) != record["evaluation_hash"] or summary["generation_hash"] != gen["generation_hash"]
                or summary["checkpoint"]["checkpoint_hash"] != gen["target"]["checkpoint_hash"]):
            raise ValueError("evaluation completion identity is corrupt")
        if record["target"] != "base" and summary["training_hash"] != plan["training_hash"]:
            raise ValueError("evaluation references a different training configuration")
        # Question count and current pinned bytes matter even when an older evaluation exists.
        pool, prompts_source = load_jsonl(plan["generation"]["prompts"], offline=True)
        _, val_source = load_jsonl(plan["validation"], ("question_id", "question", "answer"), offline=True)
        wanted = plan["generation"]["n_prompts"] or len(pool)
        if record["target"] not in {"base", "final"}:
            wanted = min(wanted, plan["generation"].get("intermediate_prompts", 128))
        selected = sorted(rows, key=lambda r: r["prompt_index"])[:wanted]
        if (len(selected) != wanted or summary["evidence"]["n_answers"] != wanted
                or analysis["selected_answers_sha256"] != canonical_hash(selected)
                or protocol["prompts_source"] != prompts_source or summary["utility"]["reference_source"] != val_source):
            continue
        found.add(record["target"])
    return targets <= found


def upload_complete(run, repo, *, configuration=False):
    receipt = read_json(Path(run) / "upload_receipts.json", {}).get(repo)
    current = read_json(Path(run) / "upload_receipt.json")
    if current and current.get("repo") == repo:
        receipt = current
    if not repo or not receipt or receipt.get("repo") != repo or not receipt.get("commit_oid") or not receipt.get("private"):
        return False
    if configuration:
        from study_results import configuration_files
        from upload import stopped_writers
        with stopped_writers(run):
            _, manifest = configuration_files(run, repo)
        return receipt.get("publication") == "configuration" and receipt["artifact_hash"] == manifest["artifact_hash"]
    from upload import upload_plan, stopped_writers
    import hashlib
    with stopped_writers(run):
        _, files = upload_plan(run, repo)
    digest = canonical_hash({k: hashlib.sha256(v).hexdigest() for k, v in sorted(files.items())})
    return receipt["artifact_hash"] == digest


def manifest_path(worker, plan):
    path = Path(worker) / "manifests" / (canonical_hash(plan) + ".json")
    if path.exists() and read_json(path) != plan:
        raise ValueError("immutable stage manifest differs")
    if not path.exists():
        atomic_json(path, plan)
    return path


def stage_commands(work, entry, worker):
    run = Path(work["runs_root"]) / entry["run_id"]
    training = {**entry["plans"][0], "snapshot_epochs": entry["snapshot_epochs"]}
    commands = [("train", [sys.executable, "-m", "student.train", "--run-dir", str(run),
                            "--manifest", str(manifest_path(worker, training))])]
    for plan in entry["plans"]:
        commands.append(("evaluate:" + canonical_hash(plan)[:12], [sys.executable, "evaluate.py", "--train-run", str(run),
                         "--manifest", str(manifest_path(worker, plan)), "--snapshots", "all"]))
    for repo in sorted({p["output_repo"] for p in entry["plans"] if p.get("output_repo")}):
        commands.append(("upload:" + repo, [sys.executable, "upload.py", str(run), "--repo", repo]))
    for repo in sorted({p["results_repo"] for p in entry["plans"] if p.get("results_repo")}):
        commands.append(("upload:" + repo, [sys.executable, "upload.py", str(run), "--repo", repo, "--configuration"]))
    return commands


class Interrupted(Exception):
    pass


class Stop:
    requested = False
    signum = None

    def receive(self, signum, _frame):
        self.requested, self.signum = True, signum


def run_child(command, stop, *, cwd=ROOT, grace=540, online=False):
    env = dict(os.environ, HF_HUB_OFFLINE="0" if online or Path(command[1]).name == "upload.py" else "1",
               HF_HUB_DOWNLOAD_TIMEOUT="15", HF_HUB_ETAG_TIMEOUT="15")
    child = subprocess.Popen(command, cwd=cwd, env=env, start_new_session=True)
    sent_at = None
    while child.poll() is None:
        if stop.requested and sent_at is None:
            os.killpg(child.pid, signal.SIGTERM)
            sent_at = time.monotonic()
        if sent_at is not None and time.monotonic() - sent_at > grace:
            os.killpg(child.pid, signal.SIGKILL)
            child.wait()
            raise RuntimeError("child exceeded checkpoint grace; no automatic continuation; inspect recovery artifacts")
        time.sleep(.1)
    if stop.requested and (child.returncode in (0, -signal.SIGTERM) or online or Path(command[1]).name == "upload.py"):
        raise Interrupted("time-limit warning: child exited and released its locks")
    if child.returncode:
        raise RuntimeError(f"stage exit {child.returncode}: {command}")


def sbatch_command(work, worklist, *, predecessor=None, retry_failed=False):
    worker = Path(worklist).resolve().parent
    command = ["sbatch", "--parsable", "--nodes=1", "--gres=gpu:1", "--ntasks=1",
               "--partition=gtx", "--exclude=cook033,cook034", "--cpus-per-task=4", "--mem=24G",
               "--time=00:05:00" if work.get("smoke") else "--time=01:25:00",
               "--signal=B:USR1@120" if work.get("smoke") else "--signal=B:USR1@600",
               "--job-name=dpw-" + work["assignment_hash"][:12], "--chdir=" + work["repo_root"],
               "--output=" + str(worker / "slurm-%j.out")]
    command.append("--requeue" if work["continuation"] == "requeue" else "--no-requeue")
    if predecessor:
        command.append("--dependency=afterany:" + str(predecessor))
    command.extend([str(Path(work["repo_root"]) / "cluster" / "pipeline.sbatch"), "--work-list", str(Path(worklist).resolve())])
    if retry_failed:
        command.append("--retry-failed")
    return command


def accepted_job(output):
    value = output.strip().split(";")[0]
    if not value.isdigit():
        raise ValueError(f"Slurm did not return a parsable job ID: {output!r}; inspect squeue before retrying")
    return value


def arrange_continuation(work, worklist, *, execute=subprocess.check_output):
    job = os.environ.get("SLURM_JOB_ID")
    if not job or not job.isdigit():
        raise ValueError("continuation requires a Slurm job ID")
    mode = work["continuation"]
    if mode == "none":
        return {"state": "manual_resume_required"}
    restart = int(os.environ.get("SLURM_RESTART_COUNT", "0"))
    token = f"{job}:{restart}"
    path = Path(worklist).parent / "continuations.json"
    records = read_json(path, {})
    if token in records:
        if records[token]["state"] == "accepted":
            return records[token]
        raise ValueError("continuation already requested/ambiguous; inspect squeue, do not submit another successor")
    command = ["scontrol", "requeue", job] if mode == "requeue" else sbatch_command(work, worklist, predecessor=job)
    record = {"state": "requesting", "predecessor": job, "restart": restart, "mode": mode, "command": command}
    records[token] = record
    atomic_json(path, records)  # Persist intent before a possibly successful but disconnected sbatch.
    try:
        output = execute(command, text=True, stderr=subprocess.STDOUT)
        record.update(state="accepted", successor=job if mode == "requeue" else accepted_job(output))
        atomic_json(path, records)
        return record
    except (OSError, subprocess.CalledProcessError, ValueError) as exc:
        record.update(state="unconfirmed", error=str(exc))
        atomic_json(path, records)
        raise


def run_pipeline(work, worklist, stop, *, retry_failed=False, uploads_only=False, runner=run_child):
    worker = Path(worklist).resolve().parent
    state = read_json(worker / "status.json", {"runs": {}})
    state.update(state="running", job_id=os.environ.get("SLURM_JOB_ID"), operation=None,
                 scientific_utility_gate="unconfigured", last_error=None)
    def save():
        state["updated_at"] = time.time()
        atomic_json(worker / "status.json", state)
    if retry_failed:
        for item in state["runs"].values():
            if item.get("state") == "failed":
                item.update(state="pending", last_error=None)
    save()
    for entry in work["entries"]:
        run = Path(work["runs_root"]) / entry["run_id"]
        item = state["runs"].setdefault(entry["training_hash"], {"run_id": entry["run_id"], "state": "pending"})
        if item.get("state") == "failed":
            continue
        if stop.requested:
            raise Interrupted()
        try:
            with locked(run / ".pipeline.lock"):
                commands = stage_commands(work, entry, worker)
                for operation, command in commands:
                    if stop.requested:
                        raise Interrupted()
                    if operation == "train":
                        complete = training_complete(run, entry)
                    elif operation.startswith("evaluate:"):
                        plan = next(p for p in entry["plans"] if canonical_hash(p).startswith(operation.split(":")[1]))
                        complete = evaluation_complete(run, plan, entry["snapshot_epochs"])
                    else:
                        complete = upload_complete(run, operation.split(":", 1)[1], **({"configuration": True} if "--configuration" in command else {}))
                    if complete:
                        continue
                    if uploads_only and not operation.startswith("upload:"):
                        raise ValueError("compute artifacts are incomplete; uploads-only cannot train/evaluate on login node")
                    state.update(operation=operation, current_run=entry["run_id"])
                    item.update(state="compute_complete" if operation.startswith("upload:") else "running", operation=operation)
                    save()
                    try:
                        runner(command, stop, cwd=work["repo_root"])
                        if operation.startswith("upload:"):
                            receipts = read_json(run / "upload_receipts.json", {})
                            receipt = read_json(run / "upload_receipt.json")
                            if receipt and receipt.get("repo") == operation.split(":", 1)[1]:
                                receipts[receipt["repo"]] = receipt
                                atomic_json(run / "upload_receipts.json", receipts)
                    except Interrupted:
                        item["state"] = "interrupted"
                        state["state"] = "interrupted"
                        save()
                        raise
                    except Exception as exc:
                        if not operation.startswith("upload:"):
                            raise
                        item.update(state="upload_pending", last_error=str(exc))
                        save()
                        continue  # Preserve completed compute; do not keep allocating GPUs for network retries.
                    if operation == "train" and not training_complete(run, entry):
                        raise ValueError("training exited without a complete adapter/DONE")
                    if operation.startswith("evaluate:") and not evaluation_complete(run, plan, entry["snapshot_epochs"]):
                        raise ValueError("evaluation exited without the requested complete artifacts")
                shared = {p["results_repo"] for p in entry["plans"] if p.get("results_repo")}
                repos = {p["output_repo"] for p in entry["plans"] if p.get("output_repo")} | shared
                missing = [repo for repo in sorted(repos) if not upload_complete(run, repo, **({"configuration": True} if repo in shared else {}))]
                item["state"] = "fully_complete" if repos and not missing else "upload_pending" if repos else "compute_complete"
                item["pending_uploads"] = [shlex.join(["python", "upload.py", str(run), "--repo", repo] + (["--configuration"] if repo in shared else [])) for repo in missing]
                if not repos:
                    item.update(publication="not_requested", last_error=None)
        except Interrupted:
            state["state"] = "interrupted"
            save()
            raise
        except Exception as exc:
            item.update(state="failed", last_error=str(exc))
            state["last_error"] = str(exc)
        save()
    values = [v["state"] for v in state["runs"].values()]
    state.update(state="failed" if "failed" in values else "upload_pending" if "upload_pending" in values
                 else "compute_complete" if "compute_complete" in values else "fully_complete",
                 operation=None, current_run=None)
    save()
    return state


def progress_digest(work):
    """Detect a time-limit loop that makes no durable progress; no checkpoint unpickling."""
    progress = []
    for description in preparations(work).values():
        progress.append(read_json(Path(description["output_dir"]) / "PREPARED.json"))
    for entry in work["entries"]:
        run = Path(work["runs_root"]) / entry["run_id"]
        progress.append(read_json(run / "checkpoint_info.json"))
        progress.append(read_json(run / "DONE"))
        progress.append(read_json(run / "evaluation_index.json"))
        for path in sorted((run / "evaluations").glob("**/generations.jsonl")):
            progress.append((str(path), path.stat().st_size))
        for path in sorted((run / "evaluations").glob("**/reading-mode/*.json")):
            progress.append((str(path), path.stat().st_size, path.stat().st_mtime_ns))
        progress.append(read_json(run / "upload_receipt.json"))
    # Base collection can be the first interrupted stage of an otherwise completed run.
    for path in sorted((Path(work["runs_root"]) / "base-evaluations").glob("*/generations.jsonl")):
        progress.append((str(path), path.stat().st_size))
    for path in sorted((Path(work["runs_root"]) / "base-evaluations").glob("*/reading-mode/*.json")):
        progress.append((str(path), path.stat().st_size, path.stat().st_mtime_ns))
    return canonical_hash(progress)


def prepare_worklist(work, worklist, stop, *, runner=run_child, local=False):
    from prepare_data import verify_prepared
    worker = Path(worklist).resolve().parent
    for digest, description in preparations(work).items():
        if verify_prepared(description):
            continue
        if stop.requested:
            raise Interrupted()
        state = read_json(worker / "status.json", {"runs": {}})
        state.update(state="preparing", operation="prepare:" + digest[:12], current_run=None,
                     job_id=os.environ.get("SLURM_JOB_ID"), last_error=None)
        atomic_json(worker / "status.json", state)
        command = [sys.executable, "prepare_data.py", "--manifest", str(manifest_path(worker, description))]
        if local:
            command.append("--local")
        runner(command, stop, cwd=work["repo_root"])
        if not verify_prepared(description):
            raise ValueError("preparation exited without complete validated outputs")


def validate_worker_inputs(work, worker, *, persistent=False):
    inputs = cached_inputs(work["entries"], persistent=persistent)
    expected = work.get("inputs")  # Preserve old work lists with submission-time fingerprints.
    if expected is None:
        path = Path(worker) / "inputs.json"
        expected = read_json(path)
        if expected is None:
            atomic_json(path, inputs)
            return inputs
    if inputs != expected:
        raise ValueError("cached inputs differ from the frozen content digests")
    return inputs


def publish_experiment(work, worklist, stop):
    """Run after releasing the worker lock; the uploader acquires all writer locks.

    Network failures never keep a GPU chain alive. The same explicit command can
    be retried on the login node, including after an upload-time warning.
    """
    command = [sys.executable, "upload.py", work["runs_root"], "--experiment",
               "--work-list", str(Path(worklist).resolve()), "--repo", work["experiment_repo"]]
    try:
        run_child(command, stop, cwd=work["repo_root"])
        receipt = read_json(Path(worklist).parent / "experiment_upload_receipt.json", {})
        if receipt.get("repo") != work["experiment_repo"] or not receipt.get("commit_oid"):
            raise ValueError("experiment upload exited without its commit receipt")
    except Exception as exc:
        with locked(Path(worklist).parent / ".worker.lock"):
            state = read_json(Path(worklist).parent / "status.json", {})
            state.update(state="upload_pending", last_error=str(exc), pending_uploads=[shlex.join(command)])
            atomic_json(Path(worklist).parent / "status.json", state)
        print(f"Experiment upload pending. Retry without allocating a GPU: {shlex.join(command)}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    lists = parser.add_mutually_exclusive_group(required=True)
    lists.add_argument("--work-list")
    lists.add_argument("--quality-work-list", help="frozen checkpoint quality evaluation")
    parser.add_argument("--quality-stage", choices=["serial", "teacher", "shard"], default="serial")
    parser.add_argument("--quality-shard", type=int)
    parser.add_argument("--retry-failed", action="store_true")
    parser.add_argument("--uploads-only", action="store_true")
    parser.add_argument("--local", action="store_true", help="explicit local fixture/pilot execution, never implicit on login node")
    args = parser.parse_args(argv)
    if args.quality_work_list:
        from quality_job import worker
        return worker(Path(args.quality_work_list), args.quality_stage, args.quality_shard)
    work = load_worklist(args.work_list)
    worker = Path(args.work_list).resolve().parent
    stop = Stop()
    for signum in (signal.SIGUSR1, signal.SIGTERM, signal.SIGINT):
        signal.signal(signum, stop.receive)
    with locked(worker / ".worker.lock"), report_errors(worker):
        if work.get("smoke"):
            from cluster.smoke import run_smoke
            return run_smoke(work, args.work_list, stop)
        if not args.local and not args.uploads_only:
            if not os.environ.get("SLURM_JOB_ID"):
                parser.error("compute requires a Slurm allocation; login node supports --uploads-only")
            import torch
            if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
                raise ValueError("expected exactly one Slurm-visible CUDA GPU; refusing CPU fallback")
        before = progress_digest(work)
        try:
            if not args.uploads_only:
                prepare_worklist(work, args.work_list, stop, local=args.local)
                validate_worker_inputs(work, worker, persistent=not args.local)
            state = run_pipeline(work, args.work_list, stop, retry_failed=args.retry_failed, uploads_only=args.uploads_only)
            if not args.uploads_only:
                summary = worker / "summary.csv"
                command = [sys.executable, "aggregate.py"] + [str(Path(work["runs_root"]) / e["run_id"]) for e in work["entries"]]
                run_child(command + ["--out", str(summary)], stop, cwd=work["repo_root"])
                state["summary_path"] = str(summary)
                atomic_json(worker / "status.json", state)
                print(f"Worker results: {summary}", flush=True)
        except Interrupted:
            state = read_json(worker / "status.json", {})
            state["state"] = "interrupted"
            atomic_json(worker / "status.json", state)
            if args.local or args.uploads_only:
                return 75
            if stop.signum != signal.SIGUSR1:
                print("Stopped without a time-limit warning; no automatic continuation", flush=True)
                return 75  # scancel/SIGTERM must never resurrect a canceled job.
            if progress_digest(work) == before:
                if str(state.get("operation", "")).startswith("upload:"):
                    # A network-only interruption must not create an endless GPU requeue chain.
                    entry = next(e for e in work["entries"] if e["run_id"] == state["current_run"])
                    command = next(command for operation, command in stage_commands(work, entry, worker)
                                   if operation == state["operation"])
                    state.update(state="upload_pending", pending_uploads=[shlex.join(command)])
                    state.setdefault("runs", {}).setdefault(entry["training_hash"], {}).update(
                        state="upload_pending", pending_uploads=[shlex.join(command)])
                    atomic_json(worker / "status.json", state)
                    print(f"Upload interrupted; compute is preserved. Retry: {shlex.join(command)}", flush=True)
                    return 75
                state.update(state="failed", last_error="time limit without durable progress; inspect checkpoint/batch duration before manual retry")
                atomic_json(worker / "status.json", state)
                raise ValueError(state["last_error"])
            continuation = arrange_continuation(work, args.work_list)
            print(f"continuation: {continuation}", flush=True)
            return 0 if continuation["state"] == "accepted" else 75
    if work.get("experiment_repo") and state["state"] in {"compute_complete", "fully_complete", "upload_pending"}:
        publish_experiment(work, args.work_list, stop)
        state = read_json(worker / "status.json")
    return 1 if state["state"] == "failed" else 0


if __name__ == "__main__":
    sys.exit(main())
