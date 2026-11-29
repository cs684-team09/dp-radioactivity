"""Submit a resumable Cook job for teacher references, checkpoint scoring, and HF publication."""
import argparse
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

from checkpoint_quality import BERT_MODEL, BERT_REVISION
from experiments import (PERSON_SUBMIT_LOCK, canonical_hash, check_proof, check_storage,
                         expand_recipe, slurm_jobs)
from hf_data import file_metadata
from pipeline import (ROOT, Interrupted, Stop, accepted_job, arrange_continuation,
                      atomic_json, code_files, locked, read_json, run_child)
from study_results import commit_files

JUDGE_REPO = "bartowski/Qwen2.5-7B-Instruct-GGUF"
JUDGE_FILE = "Qwen2.5-7B-Instruct-Q4_K_M.gguf"


def freeze_inputs(spec_path, runs_root):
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
    runs = sorted({str((runs_root / p["run_id"]).resolve()) for p in plans})
    for run in runs:
        index = read_json(Path(run) / "evaluation_index.json")
        available = {entry["target"] for entry in index["evaluations"]} if index else set()
        missing = set(checkpoints) - available
        if missing:
            raise ValueError(f"{run}: missing saved evaluations for {', '.join(sorted(missing))}")
    return {"repo": repo, "runs": runs, "teacher": teacher, "student": student,
            "prompts": prompts, "n_prompts": plan["generation"]["n_prompts"], "checkpoints": checkpoints}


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
    frozen = freeze_inputs(Path(args.spec).resolve(), Path(args.runs_root))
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
        command = ["sbatch", "--parsable", "--job-name=kgw-quality", "--nodes=1", "--ntasks=1",
                   "--gres=gpu:1", "--cpus-per-task=4", "--mem=24G", "--partition=gtx",
                   "--exclude=cook033,cook034", "--time=01:25:00", "--signal=B:USR1@600",
                   "--requeue", "--chdir=" + str(ROOT), "--output=" + str(path.parent / "slurm-%j.out"),
                   str(ROOT / "cluster/pipeline.sbatch"), "--quality-work-list", str(path)]
        with locked(PERSON_SUBMIT_LOCK):
            active = slurm_jobs()
            if receipt.get("state") == "requesting" or any(job[0] == receipt.get("job_id") for job in active):
                raise ValueError("quality worker already active or submission outcome unknown; check squeue")
            if active:
                raise ValueError("wait for your active Cook jobs before submitting the quality worker")
            atomic_json(receipt_path, {"state": "requesting", "command": command})
            job = accepted_job(subprocess.check_output(command, text=True, stderr=subprocess.STDOUT))
            atomic_json(receipt_path, {"state": "accepted", "job_id": job, "command": command})
            print(f"Slurm accepted quality job {job}; logs and reports: {path.parent}", flush=True)


def score(work, path):
    out = path.parent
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
                       "--references", str(out / "teacher/generations.jsonl"),
                       "--judge-url", url + "/v1", "--judge-model", alias,
                       "--judge-identity", "llama.cpp local GGUF", "--bert-device", "cuda",
                       "--bert-batch-size", "4", "--checkpoints", *work["checkpoints"]]
            for run in work["runs"]:
                command += ["--run", run]
            subprocess.run(command, check=True)
        finally:
            if server.poll() is None:
                server.terminate()
                try:
                    server.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    server.kill()
                    server.wait()


def publish(work, path):
    from huggingface_hub import HfApi
    out = path.parent
    with locked(out / ".publish.lock"), locked(out / ".lock"):
        reports = {name: out / name for name in ("summary.json", "per-answer.csv")}
        summary = read_json(reports["summary.json"], {})
        expected = {(run, label) for run in work["runs"] for label in work["checkpoints"]}
        actual = {(row["run"], row["checkpoint"]) for row in summary.get("checkpoints", [])}
        if expected != actual or set(summary.get("metrics", {})) != {"judge", "bertscore"}:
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


def progress(out):
    teacher = out / "teacher/generations.jsonl"
    cache = out / "judge-cache.sqlite3"
    count = 0
    if cache.exists():
        with closing(sqlite3.connect(cache)) as db:
            if db.execute("SELECT 1 FROM sqlite_master WHERE name='scores'").fetchone():
                count = db.execute("SELECT count(*) FROM scores").fetchone()[0]
    return (teacher.stat().st_size if teacher.exists() else 0, count, (out / "summary.json").exists())


def worker(path):
    path = path.resolve()
    work = validate_work(path)
    import torch
    if not os.getenv("SLURM_JOB_ID") or not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise ValueError("quality evaluation requires one Slurm-visible CUDA GPU")
    stop = Stop()
    for signum in (signal.SIGUSR1, signal.SIGTERM, signal.SIGINT):
        signal.signal(signum, stop.receive)
    out = path.parent
    with locked(out / ".worker.lock"):
        before = progress(out)
        retry = [sys.executable, "quality_job.py", "publish", "--out", str(out)]
        stage = "teacher"
        try:
            prompts = work["prompts"]
            if not (out / "teacher/DONE").exists():
                print("Generating clean teacher references", flush=True)
                run_child([sys.executable, "-um", "teacher.generate", "--run-dir", str(out / "teacher"),
                           "--prompts", prompts["repo_id"], "--prompts-revision", prompts["revision"],
                           "--prompts-filename", prompts["filename"], "--model", work["teacher"]["repo_id"],
                           "--model-revision", work["teacher"]["revision"],
                           "--student-revision", work["student"]["revision"], "--delta", "0",
                           "--n-prompts", str(work["n_prompts"])], stop)
            stage = "score"
            if not (out / "summary.json").exists():
                print("Scoring saved checkpoints with the local judge and BERTScore", flush=True)
                run_child([sys.executable, "quality_job.py", "score", "--out", str(out)], stop)
            stage = "publish"
            print("Publishing completed answer-quality reports", flush=True)
            run_child(retry, stop, online=True)
        except Interrupted:
            if stage != "publish" and stop.signum == signal.SIGUSR1 and progress(out) != before:
                arrange_continuation(work, path)
                return 0
            if stage != "publish":
                print("Stopped without a continuation; see the Slurm log and resume with the same output directory.")
                return 75
            print(f"Upload pending. Retry on the login node: HF_HUB_OFFLINE=0 {shlex.join(retry)}", file=sys.stderr)
            return 75
        except RuntimeError:
            if stage != "publish":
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
    for action in ("submit", "score", "publish"):
        command = launch if action == "submit" else commands.add_parser(action)
        command.add_argument("--out", required=True)
    args = parser.parse_args()
    path = Path(args.out).resolve() / "worklist.json"
    try:
        if args.action == "submit":
            submit(args, path)
        elif args.action == "score" and not os.getenv("SLURM_JOB_ID"):
            raise ValueError("scoring requires a Cook allocation")
        elif args.action == "score":
            score(validate_work(path), path)
        else:
            publish(validate_work(path, check_code=False), path)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
