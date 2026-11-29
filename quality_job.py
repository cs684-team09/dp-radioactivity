"""Submit a resumable Cook job for teacher references, checkpoint scoring, and HF publication."""
import argparse
import csv
import json
import os
import shlex
import shutil
import signal
import socket
import sqlite3
import subprocess
import sys
import time
from contextlib import closing
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

from checkpoint_quality import BERT_MODEL, BERT_REVISION, load_collections, match_questions
from experiments import (PERSON_SUBMIT_LOCK, canonical_hash, check_proof, check_storage,
                         expand_recipe, slurm_jobs)
from hf_data import file_metadata, read_jsonl
from pipeline import (ROOT, Interrupted, Stop, accepted_job, arrange_continuation,
                      atomic_json, code_files, locked, manifest_path, read_json, run_child)
from study_results import commit_files

JUDGE_REPO = "bartowski/Qwen2.5-7B-Instruct-GGUF"
JUDGE_FILE = "Qwen2.5-7B-Instruct-Q4_K_M.gguf"


def freeze_inputs(spec_path, runs_root, score_prompts=None):
    spec = json.loads(spec_path.read_text())
    plans = expand_recipe(spec, base_dir=spec_path.parent, ready=True)
    plan = plans[0]
    prompts = plan["generation"]["prompts"]
    teacher = plan["training"]["teacher"]
    student = plan["training"]["model"]
    repo = plan.get("results_repo")
    checkpoints = ["base", *(f"epoch-{epoch:g}" for epoch in plan["snapshot_epochs"]), "final"]
    if not repo or "repo_id" not in prompts or not plan["generation"]["n_prompts"]:
        raise ValueError("quality submission requires a results_repo, pinned HF prompts, and generation.n_prompts")
    if any((p.get("results_repo"), p["training"]["teacher"], p["training"]["model"],
            p["generation"]["prompts"], p["generation"]["n_prompts"], p["snapshot_epochs"]) !=
           (repo, teacher, student, prompts, plan["generation"]["n_prompts"], plan["snapshot_epochs"]) for p in plans):
        raise ValueError("select one study with matching teacher, student, prompt settings and results repo")
    run_plans = {str((runs_root / p["run_id"]).resolve()): p for p in plans}
    runs = sorted(run_plans)
    for run in runs:
        index = read_json(Path(run) / "evaluation_index.json")
        available = {entry["target"] for entry in index["evaluations"]} if index else set()
        missing = set(checkpoints) - available
        if missing:
            raise ValueError(f"{run}: missing saved evaluations for {', '.join(sorted(missing))}")
    return {"repo": repo, "runs": runs, "teacher": teacher, "student": student,
            "prompts": prompts, "n_prompts": score_prompts or plan["generation"]["n_prompts"],
            "checkpoints": checkpoints,
            **({"score_prompts": score_prompts, "run_plans": run_plans} if score_prompts else {})}


def validate_work(path, *, check_code=True):
    work = read_json(path)
    if not work or canonical_hash({k: v for k, v in work.items() if k != "hash"}) != work.get("hash"):
        raise ValueError("quality work list is missing or modified")
    if check_code and work["code"] != code_files():
        raise ValueError("the checkout changed since submission")
    return work


def submit(args, path):
    if os.getenv("SLURM_JOB_ID"):
        raise ValueError("submit the quality job from the Cook login node")
    from huggingface_hub import HfApi, hf_hub_download, snapshot_download
    try:
        if version("bert-score") != "0.3.13":
            raise ValueError("install bert-score==0.3.13 in the Cook environment")
    except PackageNotFoundError as exc:
        raise ValueError("install bert-score==0.3.13 in the Cook environment") from exc
    if not shutil.which("llama-server"):
        raise ValueError("load the Cook llama.cpp module so llama-server is on PATH")
    check_proof(args.cook_proof, "requeue")
    frozen = freeze_inputs(Path(args.spec).resolve(), Path(args.runs_root), args.n_prompts)
    frozen["parallel_limit"] = min(args.max_parallel or 4, len(frozen["runs"])) if args.parallel else 0
    check_storage(path.parent)
    info = HfApi().repo_info(frozen["repo"], repo_type="model")
    if not info.private:
        raise ValueError("expected an existing private Hugging Face model repo")
    with locked(path.parent / ".submit.lock"):
        old = read_json(path)
        if old:
            work = validate_work(path)
            if any(work[k] != v for k, v in frozen.items()):
                raise ValueError("quality work list belongs to different inputs; choose a new --out")
        else:
            if any((path.parent / name).exists() for name in ("teacher", "summary.json", "judge-cache.sqlite3")):
                raise ValueError("choose a new --out directory for this quality job")
            prompts = frozen["prompts"]
            hf_hub_download(prompts["repo_id"], prompts["filename"], revision=prompts["revision"], repo_type="dataset")
            for model in (frozen["teacher"], frozen["student"]):
                snapshot_download(model["repo_id"], revision=model["revision"], ignore_patterns=["onnx/*"])
            revision = HfApi().model_info(JUDGE_REPO).sha
            model_path = hf_hub_download(JUDGE_REPO, JUDGE_FILE, revision=revision)
            snapshot_download(BERT_MODEL, revision=BERT_REVISION,
                              allow_patterns=["*.json", "*.txt", "model.safetensors"])
            work = {**frozen, "code": code_files(), "continuation": "requeue",
                    "judge_revision": revision, "judge_path": model_path}
            work["hash"] = canonical_hash(work)
            atomic_json(path, work)
        if (path.parent / "upload_receipt.json").exists():
            print(f"Already published. See {path.parent / 'upload_receipt.json'}")
            return
        receipt_path = path.parent / "submission.json"
        receipt = read_json(receipt_path, {})
        with locked(PERSON_SUBMIT_LOCK):
            active = slurm_jobs()
            if receipt.get("state") == "requesting":
                raise ValueError(f"unconfirmed quality submission; check squeue and {receipt_path}")
            if active:
                raise ValueError("wait for your active Cook jobs before submitting the quality worker")
            submit_stages(work, path, receipt_path)


def submit_stages(work, path, receipt_path, *, execute=subprocess.check_output):
    out = path.parent
    gpu = ["--gres=gpu:1", "--cpus-per-task=4", "--mem=24G", "--partition=gtx",
           "--exclude=cook033,cook034", "--time=01:25:00", "--signal=B:USR1@600", "--requeue"]
    worker = [str(ROOT / "cluster/pipeline.sbatch"), "--quality-work-list", str(path)]
    jobs = {}

    def queue(label, resources, command, dependencies=()):
        batch = ["sbatch", "--parsable", "--job-name=kgw-quality-" + label, "--nodes=1", "--ntasks=1",
                 "--chdir=" + str(ROOT), "--output=" + str(out / f"{label}-%j.out"), *resources]
        if dependencies:
            batch += ["--kill-on-invalid-dep=yes", "--dependency=" + ",".join(dependencies)]
        batch += command
        atomic_json(receipt_path, {"state": "requesting", "stage": label, "jobs": jobs, "command": batch})
        job_id = accepted_job(execute(batch, text=True, stderr=subprocess.STDOUT))
        jobs[label] = job_id
        atomic_json(receipt_path, {"state": "accepted", "jobs": jobs})
        print(f"Slurm accepted quality {label} job {job_id}; logs and reports: {out}", flush=True)
        return job_id

    limit = work["parallel_limit"]
    if not limit:
        queue("serial", gpu, worker)
        return jobs
    teacher = [] if (out / "shared-questions.json").is_file() else [
        "afterok:" + queue("teacher", gpu, [*worker, "--quality-stage", "teacher"])]
    lanes = [None] * limit
    shards = []
    for i, run in enumerate(work["runs"]):
        if (out / "workers" / Path(run).name / "summary.json").is_file():
            continue
        lane = i % limit
        previous = ["afterany:" + lanes[lane]] if lanes[lane] else []
        lanes[lane] = queue(f"worker-{i}", gpu, [*worker, "--quality-stage", "shard",
                                                "--quality-shard", str(i)], [*teacher, *previous])
        shards.append(lanes[lane])
    dependencies = ["afterok:" + ":".join(shards)] if shards else teacher
    queue("publish", [], [str(ROOT / "cluster/tasks.sbatch"), "python", "quality_job.py",
                          "publish", "--out", str(out)], dependencies)
    return jobs


def select_shard(work, out, shard):
    if shard is None or not 0 <= shard < len(work["runs"]) or not work.get("parallel_limit"):
        raise ValueError("invalid quality worker shard")
    run = work["runs"][shard]
    plans = work.get("run_plans", {})
    return {**work, "runs": [run], "run_plans": {run: plans[run]} if run in plans else {}}, out / "workers" / Path(run).name


def score(work, path, shard=None):
    root = out = path.parent
    if shard is not None:
        work, out = select_shard(work, root, shard)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    alias = f"{JUDGE_REPO}@{work['judge_revision']}/{JUDGE_FILE}"
    command = ["llama-server", "-m", work["judge_path"], "--alias", alias,
               "--host", "127.0.0.1", "--port", str(port), "--device", "CUDA0",
               "-ngl", "99", "-c", "4096", "-np", "1", "-t", "4"]
    with (out / "judge-server.log").open("a") as log:
        server = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
        try:
            for _ in range(120):
                if server.poll() is not None:
                    raise ValueError(f"llama-server exited; inspect {log.name}")
                try:
                    with urlopen(url + "/health", timeout=2) as response:
                        if json.load(response).get("status") == "ok":
                            break
                except URLError:
                    pass
                time.sleep(1)
            else:
                raise ValueError(f"llama-server did not become ready; inspect {log.name}")
            command = [sys.executable, "-u", "checkpoint_quality.py", "--out", str(out),
                       "--references", str(root / "teacher/generations.jsonl"),
                       "--judge-url", url + "/v1", "--judge-model", alias,
                       "--judge-identity", "llama.cpp local GGUF", "--bert-device", "cuda",
                       "--bert-batch-size", "4", "--checkpoints", *work["checkpoints"]]
            for run in work["runs"]:
                command += ["--run", run]
            if shard is not None:
                command += ["--question-ids-file", str(root / "shared-questions.json")]
            elif work.get("score_prompts"):
                command += ["--limit", str(work["score_prompts"])]
            subprocess.run(command, check=True)
        finally:
            if server.poll() is None:
                server.terminate()
                try:
                    server.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    server.kill()
                    server.wait()


def combine_reports(work, out):
    ids = read_json(out / "shared-questions.json")
    if not ids:
        raise ValueError("the shared question list is missing or empty")
    combined = None
    summaries = []
    fieldnames = None
    rows = []
    for run in work["runs"]:
        worker_out = out / "workers" / Path(run).name
        summary = read_json(worker_out / "summary.json")
        if not summary or summary["question_ids"] != ids:
            raise ValueError(f"incomplete or differently sampled quality report: {run}")
        checkpoints = summary["checkpoints"]
        if [(c["run"], c["checkpoint"], c["n_answers"]) for c in checkpoints] != [
                (run, label, len(ids)) for label in work["checkpoints"]]:
            raise ValueError(f"checkpoint report is incomplete: {run}")
        protocol = {k: v for k, v in summary.items() if k != "checkpoints"}
        if combined is not None and combined != protocol:
            raise ValueError(f"checkpoint scoring settings differ: {run}")
        combined = protocol
        summaries.extend(checkpoints)
        with (worker_out / "per-answer.csv").open(newline="") as handle:
            reader = csv.DictReader(handle)
            if not reader.fieldnames or fieldnames and reader.fieldnames != fieldnames:
                raise ValueError(f"checkpoint CSV columns differ: {run}")
            fieldnames = reader.fieldnames
            batch = list(reader)
        if [(r["run"], r["checkpoint"], r["question_id"]) for r in batch] != [
                (run, label, str(qid)) for label in work["checkpoints"] for qid in ids]:
            raise ValueError(f"checkpoint CSV does not cover the shared questions: {run}")
        rows.extend(batch)
    temp = out / "per-answer.csv.tmp"
    with temp.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(out / "per-answer.csv")
    atomic_json(out / "summary.json", {**combined, "checkpoints": summaries})


def publish(work, path):
    from huggingface_hub import HfApi
    out = path.parent
    with locked(out / ".publish.lock"), locked(out / ".lock"):
        if work.get("parallel_limit"):
            combine_reports(work, out)
        reports = {name: out / name for name in ("summary.json", "per-answer.csv")}
        summary = read_json(reports["summary.json"], {})
        expected = {(run, label) for run in work["runs"] for label in work["checkpoints"]}
        actual = {(row["run"], row["checkpoint"]) for row in summary.get("checkpoints", [])}
        if (expected != actual or set(summary.get("metrics", {})) != {"judge", "bertscore"}
                or work.get("score_prompts") and len(summary["question_ids"]) != work["score_prompts"]):
            raise ValueError("quality report does not cover every configured run and checkpoint")
        digest = canonical_hash({name: file_metadata({"path": str(p)}, p)["sha256"] for name, p in reports.items()})
        receipt_path = out / "upload_receipt.json"
        receipt = read_json(receipt_path, {})
        if receipt.get("report_hash") == digest and receipt.get("repo") == work["repo"]:
            return
        prefix = f"answer-quality/{work['hash'][:12]}"
        commit = commit_files(HfApi(), work["repo"], {f"{prefix}/{name}": p for name, p in reports.items()},
                              "Publish checkpoint answer-quality evaluation")
        receipt = {"repo": work["repo"], "prefix": prefix, "commit_oid": commit.oid, "report_hash": digest}
        atomic_json(receipt_path, receipt)
        print(f"Published {work['repo']}/{prefix} at {commit.oid}", flush=True)


def progress(out, work):
    teacher = out / "teacher/generations.jsonl"
    cache = out / "judge-cache.sqlite3"
    count = 0
    if cache.exists():
        with closing(sqlite3.connect(cache)) as db:
            if db.execute("SELECT 1 FROM sqlite_master WHERE name='scores'").fetchone():
                count = db.execute("SELECT count(*) FROM scores").fetchone()[0]
    collections = set()
    for path in work.get("run_plans", {}):
        run = Path(path)
        for entry in read_json(run / "evaluation_index.json", {}).get("evaluations", []):
            collections.add(run / entry["generation_dir"] / "generations.jsonl")
    generated = sum(path.stat().st_size for path in collections if path.exists())
    extended = len(list((out / "extended").glob("*.json")))
    return (teacher.stat().st_size if teacher.exists() else 0, count, (out / "summary.json").exists(),
            (out / "shared-questions.json").exists(),
            generated, extended)


def extend_answers(work, out, stop):
    """Expand only the existing evaluation collections, keeping their decoding settings."""
    for run, plan in work.get("run_plans", {}).items():
        completed = out / "extended" / (plan["training_hash"] + ".json")
        if completed.exists():
            continue
        count = str(work["score_prompts"])
        print(f"Extending saved evaluations for {Path(run).name} to {count} answers", flush=True)
        run_child([sys.executable, "evaluate.py", "--train-run", run,
                   "--manifest", str(manifest_path(out, plan)),
                   "--n-prompts", count, "--intermediate-prompts", count,
                   "--snapshots", *[label for label in work["checkpoints"] if label != "base"]], stop)
        atomic_json(completed, {"n_prompts": work["score_prompts"]})


def teacher_references(work, out, stop):
    prompts = work["prompts"]
    if not (out / "teacher/DONE").exists():
        print("Generating clean teacher references", flush=True)
        run_child([sys.executable, "-um", "teacher.generate", "--run-dir", str(out / "teacher"),
                   "--prompts", prompts["repo_id"], "--prompts-revision", prompts["revision"],
                   "--prompts-filename", prompts["filename"], "--model", work["teacher"]["repo_id"],
                   "--model-revision", work["teacher"]["revision"],
                   "--student-revision", work["student"]["revision"], "--delta", "0",
                   "--n-prompts", str(work["n_prompts"])], stop)
    selection = out / "shared-questions.json"
    if work.get("parallel_limit") and not selection.exists():
        refs = read_jsonl(out / "teacher/generations.jsonl", ("question_id", "question", "answer"))
        if work.get("score_prompts"):
            if len(refs) != work["score_prompts"]:
                raise ValueError("teacher answer count differs from the requested shared question count")
            ids = [row["question_id"] for row in refs]
        else:
            collections = load_collections(work["runs"], work["checkpoints"])
            ids, _ = match_questions(collections, refs, None)
        atomic_json(selection, ids)


def worker(path, stage="serial", shard=None):
    path = path.resolve()
    work = validate_work(path)
    import torch
    if not os.getenv("SLURM_JOB_ID") or not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise ValueError("quality evaluation requires one Slurm-visible CUDA GPU")
    stop = Stop()
    for signum in (signal.SIGUSR1, signal.SIGTERM, signal.SIGINT):
        signal.signal(signum, stop.receive)
    root = out = path.parent
    if (stage != "serial") != bool(work.get("parallel_limit")) or (stage == "shard") != (shard is not None):
        raise ValueError("quality worker stage does not match the frozen submission")
    if shard is not None:
        work, out = select_shard(work, root, shard)
    with locked(out / ".worker.lock"):
        before = progress(out, work)
        retry = [sys.executable, "quality_job.py", "publish", "--out", str(out)]
        publishing = False
        try:
            if stage == "teacher":
                teacher_references(work, root, stop)
                return 0
            extend_answers(work, out, stop)
            if stage == "serial":
                teacher_references(work, root, stop)
            if not (out / "summary.json").exists():
                print("Scoring saved checkpoints with the local judge and BERTScore", flush=True)
                command = [sys.executable, "quality_job.py", "score", "--out", str(root)]
                if shard is not None:
                    command += ["--shard", str(shard)]
                run_child(command, stop)
            if stage == "shard":
                return 0
            publishing = True
            print("Publishing completed answer-quality reports", flush=True)
            run_child(retry, stop, online=True)
        except Interrupted:
            if not publishing and stop.signum == signal.SIGUSR1 and progress(out, work) != before:
                arrange_continuation(work, out / "worklist.json")
                return 0
            if not publishing:
                print("Stopped without a continuation; see the Slurm log and resume with the same output directory.")
                return 75
            print(f"Upload pending. Retry on the login node: HF_HUB_OFFLINE=0 {shlex.join(retry)}", file=sys.stderr)
            return 75
        except RuntimeError:
            if not publishing:
                raise
            print(f"Upload pending. Retry on the login node: HF_HUB_OFFLINE=0 {shlex.join(retry)}", file=sys.stderr)
            return 75
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    launch = commands.add_parser("submit")
    launch.add_argument("--spec", required=True)
    launch.add_argument("--runs-root", required=True)
    launch.add_argument("--cook-proof", required=True)
    launch.add_argument("--n-prompts", type=int,
                        help="extend saved student answers as needed and score this many questions at every checkpoint")
    launch.add_argument("--parallel", action="store_true", help="submit one independent GPU worker per configuration")
    launch.add_argument("--max-parallel", type=int, help="maximum simultaneous GPU workers with --parallel (default: 4)")
    for action in ("submit", "score", "publish"):
        command = launch if action == "submit" else commands.add_parser(action)
        command.add_argument("--out", required=True)
        if action == "score":
            command.add_argument("--shard", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.action == "submit" and args.n_prompts is not None and args.n_prompts < 1:
        parser.error("--n-prompts must be positive")
    if args.action == "submit" and args.max_parallel is not None and (not args.parallel or args.max_parallel < 1):
        parser.error("--max-parallel must be positive and requires --parallel")
    path = Path(args.out).resolve() / "worklist.json"
    try:
        if args.action == "submit":
            submit(args, path)
        elif args.action == "score" and not os.getenv("SLURM_JOB_ID"):
            raise ValueError("scoring requires a Cook allocation")
        elif args.action == "score":
            score(validate_work(path), path, args.shard)
        else:
            publish(validate_work(path, check_code=False), path)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
