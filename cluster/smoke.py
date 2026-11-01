"""Opt-in five-minute Cook allocation(s). Never invoked by local tests automatically.

Submit: python -m cluster.smoke submit --directory runs/cook-smoke --continuation requeue
Add --hf-smoke-repo YOUR_NAMESPACE/private-smoke to explicitly test a tiny private upload.
The first allocation waits at a tiny DP optimizer step for Slurm's real warning;
the next allocation verifies resume against an uninterrupted four-step reference.
"""
import argparse
import getpass
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
import experiments

from experiments import canonical_hash, check_storage, slurm_jobs, slurm_cluster
from pipeline import (ROOT, Interrupted, accepted_job, arrange_continuation, atomic_json, code_files,
                      locked, read_json, run_child, sbatch_command)


def fixture(root):
    import torch
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast
    model_dir = root / "base"
    if model_dir.exists():
        return
    vocab = {t: i for i, t in enumerate(["<pad>", "<unk>", "<bos>", "<eos>", "assistant", "answer", "clean",
                                        "marked", "text", "system", "user", "Explain", "question", "number"])}
    tokenizer = Tokenizer(WordLevel(vocab, unk_token="<unk>"))
    tokenizer.pre_tokenizer = Whitespace()
    fast = PreTrainedTokenizerFast(tokenizer_object=tokenizer, pad_token="<pad>", unk_token="<unk>",
                                  bos_token="<bos>", eos_token="<eos>")
    fast.chat_template = "{% for m in messages %}{{ m['role'] }} {{ m['content'] }} {% endfor %}{% if add_generation_prompt %}assistant {% endif %}"
    fast.save_pretrained(model_dir)
    torch.manual_seed(5)
    LlamaForCausalLM(LlamaConfig(vocab_size=len(vocab), hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                               num_attention_heads=2, num_key_value_heads=2, max_position_embeddings=256,
                               pad_token_id=0, eos_token_id=3, bos_token_id=2)).save_pretrained(model_dir)
    data = root / "teacher"
    data.mkdir()
    (data / "train.jsonl").write_text("".join(json.dumps({"question_id": i, "question": f"Explain question number {i}",
        "answer": "answer marked text", "token_ids": [5, 7, 8], "num_answer_tokens": 3,
        "finished_with_eos": True}) + "\n" for i in range(8)))
    atomic_json(data / "config.json", {"model": str(model_dir), "delta": 2, "gamma": .25, "key": 15485863,
                                       "vocab_size": len(vocab)})
    (root / "validation.jsonl").write_text(json.dumps({"question_id": 100, "question": "Validation question",
                                                      "answer": "answer clean text"}) + "\n")
    (root / "evaluation.jsonl").write_text(json.dumps({"question_id": 200, "question": "Evaluation question"}) + "\n")


def child(root, run_name, hold=False):
    import torch
    from student import train
    torch.set_num_threads(1)
    fixture(root)
    if hold:
        original = train.GradientAccumulator.finish
        waited = []
        def wait_for_real_warning(self, optimizer):
            value = original(self, optimizer)
            if not waited:
                waited.append(True)
                released = []
                handler = signal.getsignal(signal.SIGTERM)
                def receive(signum, frame):
                    released.append(True)
                    handler(signum, frame)  # Preserve the real trainer's checkpoint request.
                signal.signal(signal.SIGTERM, receive)
                atomic_json(root / "signal-ready.json", {"pid": os.getpid(), "job": os.environ.get("SLURM_JOB_ID")})
                while not released:
                    time.sleep(.1)
                atomic_json(root / "signal-observed.json", {"signal": "SIGTERM", "time": time.time()})
                signal.signal(signal.SIGTERM, handler)
            return value
        train.GradientAccumulator.finish = wait_for_real_warning
    train.main(["--run-dir", str(root / run_name), "--data", str(root / "teacher"), "--model", str(root / "base"),
                "--validation", str(root / "validation.jsonl"), "--eval-prompts", str(root / "evaluation.jsonl"),
                "--mode", "dp", "--epsilon", "3", "--epochs", "1", "--batch-size", "2", "--micro-batch-size", "2",
                "--lora-r", "2", "--lora-alpha", "4", "--lora-dropout", ".2", "--max-len", "128", "--log-every", "1",
                "--snapshot-epochs", ".5", "1"])


def verify_resume(root):
    import torch
    a, b = [torch.load(root / name / "ckpt.pt", map_location="cpu", weights_only=False) for name in ("resumed", "reference")]
    before = read_json(root / "checkpoint-before.json")
    assert before["step"] == 1 and before["accountant_history"], "warning did not produce a real private checkpoint"
    assert a["step"] == b["step"] == 4
    assert a["accountant"] == b["accountant"] and a["scheduler"] == b["scheduler"]
    assert torch.equal(a["noise_rng"], b["noise_rng"]) and torch.equal(a["rng"]["cpu"], b["rng"]["cpu"])
    if a["rng"]["cuda"] is not None:
        assert all(torch.equal(x, y) for x, y in zip(a["rng"]["cuda"], b["rng"]["cuda"]))
    for key in a["lora"]:
        torch.testing.assert_close(a["lora"][key], b["lora"][key], rtol=1e-5, atol=1e-7)
    epsilon = read_json(root / "resumed" / "DONE")["epsilon"]
    assert epsilon == read_json(root / "reference" / "DONE")["epsilon"]
    metrics = [json.loads(line) for line in (root / "resumed" / "training_metrics.jsonl").read_text().splitlines()]
    assert [m["step"] for m in metrics] == [1, 2, 3, 4], "duplicate or missing training steps"
    return epsilon


def hf_probe(root, repo):
    # Probe in a separate online process: HF's offline flag is fixed at import time.
    command = [sys.executable, "-m", "cluster.smoke", "probe", "--directory", str(root)]
    if repo:
        command.extend(["--hf-smoke-repo", repo])
    env = dict(os.environ, HF_HUB_OFFLINE="0", HF_HUB_DOWNLOAD_TIMEOUT="10", HF_HUB_ETAG_TIMEOUT="10")
    try:
        subprocess.run(command, cwd=ROOT, env=env, timeout=90, check=True)
    except (OSError, subprocess.SubprocessError) as exc:
        atomic_json(root / "hf-probe.json", {"reachable": False, "upload_verified": False, "error": str(exc)})
    return read_json(root / "hf-probe.json")


def run_smoke(work, worklist, stop):
    import torch
    root = Path(worklist).resolve().parent
    if (not os.environ.get("SLURM_JOB_ID") or not torch.cuda.is_available() or torch.cuda.device_count() != 1
            or int(os.environ.get("SLURM_JOB_NUM_NODES", "0")) != 1 or int(os.environ.get("SLURM_NTASKS", "0")) != 1):
        raise ValueError("Cook smoke requires one allocated node, task, and visible CUDA GPU")
    state = read_json(root / "smoke-state.json", {"phase": 0})
    job, restart = os.environ["SLURM_JOB_ID"], int(os.environ.get("SLURM_RESTART_COUNT", "0"))
    try:
        # Verify the persistent filesystem's advisory lock with another process,
        # without requesting another allocation or starting another training stage.
        check = subprocess.run([sys.executable, "-c", "from pipeline import locked\nwith locked(" +
                                repr(str(root / ".worker.lock")) + "): pass\n"], cwd=ROOT,
                               capture_output=True, text=True, timeout=15)
        assert check.returncode != 0 and "another worker/writer" in check.stderr, "persistent worker lock did not prevent a duplicate"
        if state["phase"] == 0:
            state.update(job=job, restart=restart)
            atomic_json(root / "smoke-state.json", state)
            command = [sys.executable, "-m", "cluster.smoke", "child", "--directory", str(root), "--run-name", "resumed", "--hold"]
            try:
                run_child(command, stop, grace=90)
                raise ValueError("smoke child exited without receiving the real Slurm warning")
            except Interrupted:
                if stop.signum != signal.SIGUSR1 or not (root / "signal-observed.json").exists():
                    raise ValueError("smoke did not observe the Slurm USR1 warning and child TERM")
                ck = torch.load(root / "resumed" / "ckpt.pt", map_location="cpu", weights_only=False)
                atomic_json(root / "checkpoint-before.json", {"step": ck["step"], "accountant_history": ck["accountant"]["history"]})
                state["phase"] = 1
                atomic_json(root / "smoke-state.json", state)
                arrange_continuation(work, worklist)
                return 0
        if state["phase"] == 1:
            continuations = read_json(root / "continuations.json", {})
            previous = continuations.get(f"{state['job']}:{state['restart']}", {})
            if work["continuation"] == "requeue":
                assert job == state["job"] and restart > state["restart"], "same-worker requeue was not observed"
            else:
                assert previous.get("successor") == job and job != state["job"], "dependent successor was not observed"
                output = subprocess.check_output(["squeue", "--noheader", "--jobs", state["job"], "--format=%T"], text=True)
                assert not output.strip(), "predecessor remains active; refusing possible overlapping allocations"
            for name in ("resumed", "reference"):
                run_child([sys.executable, "-m", "cluster.smoke", "child", "--directory", str(root), "--run-name", name], stop, grace=90)
            epsilon = verify_resume(root)
            # Small generation/detection and publication allowlist exercise on the allocated GPU.
            run_child([sys.executable, "evaluate.py", "--train-run", str(root / "resumed"), "--snapshots", "all",
                       "--batch-size", "1", "--max-new-tokens", "8", "--min-answer-tokens", "0", "--min-tokens", "1",
                       "--budgets", "1", "3", "--order-seeds", "0", "1"], stop, grace=90)
            probe = hf_probe(root, work.get("hf_smoke_repo"))
            proof = {"state": "passed", "owner": getpass.getuser(), "continuation": work["continuation"],
                     "cluster": slurm_cluster(),
                     "signal_observed": True, "checkpoint_resume_verified": True, "continuation_observed": True,
                     "duplicate_prevention_verified": True,
                     "cuda": torch.cuda.get_device_name(), "code_files": work["code_files"], "epsilon": epsilon,
                     "first_job": state["job"], "final_job": job, "hf": probe, "tested_at": time.time()}
            atomic_json(root / "cook-proof.json", proof)
            atomic_json(root / "smoke-state.json", {**state, "phase": 2, "state": "passed"})
            print(f"Cook smoke passed: {root / 'cook-proof.json'}; HF={probe}", flush=True)
        return 0
    except BaseException as exc:
        atomic_json(root / "smoke-error.json", {"error": str(exc), "job": job})
        raise  # No automatic retries or fallback for smoke failures.


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["submit", "child", "probe"])
    p.add_argument("--directory", required=True)
    p.add_argument("--continuation", choices=["requeue", "dependent"], default="requeue")
    p.add_argument("--hf-smoke-repo", help="explicit private scratch repo for tiny artifact publication; omitted = read probe only")
    p.add_argument("--run-name", default="resumed")
    p.add_argument("--hold", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args(argv)
    root = Path(args.directory).resolve()
    if args.action == "child":
        return child(root, args.run_name, args.hold)
    if args.action == "probe":
        from huggingface_hub import HfApi
        try:
            HfApi().whoami()
            result = {"reachable": True, "upload_verified": False, "reason": "no explicit scratch repo selected"}
            if args.hf_smoke_repo:
                from upload import main as upload
                receipt = upload([str(root / "resumed"), "--repo", args.hf_smoke_repo])
                result.update(upload_verified=True, commit_oid=receipt["commit_oid"], repo=receipt["repo"])
            atomic_json(root / "hf-probe.json", result)
        except Exception as exc:
            atomic_json(root / "hf-probe.json", {"reachable": False, "upload_verified": False, "error": str(exc)})
        return
    work = {"schema_version": 1, "repo_root": str(ROOT), "runs_root": str(root), "sources": [], "entries": [],
            "smoke": True, "continuation": args.continuation, "owner": getpass.getuser(), "code_files": code_files(),
            "hf_smoke_repo": args.hf_smoke_repo}
    work["assignment_hash"] = canonical_hash(work)
    work["worklist_hash"] = canonical_hash(work)
    path = root / "worklist.json"
    command = sbatch_command(work, path)
    import shlex
    print(shlex.join(command))
    if args.dry_run:
        return command
    check_storage(root)
    with locked(experiments.PERSON_SUBMIT_LOCK), locked(root.parent / ".smoke-submit.lock"):
        if slurm_jobs():
            raise ValueError("this person already has active/pending Slurm jobs; wait or cancel them before the smoke")
        if path.exists():
            raise ValueError("use a new smoke directory; never overwrite a previous test or ambiguous submission")
        atomic_json(path, work)
        receipt = {"state": "requesting", "command": command}
        atomic_json(root / "submission.json", receipt)
        job = accepted_job(subprocess.check_output(command, text=True, stderr=subprocess.STDOUT))
        atomic_json(root / "submission.json", {**receipt, "state": "accepted", "job_id": job})
        print(f"Short Cook smoke accepted as {job}; results/proof will stay in {root}")


if __name__ == "__main__":
    main()
