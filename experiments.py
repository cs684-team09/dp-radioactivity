"""Expand recipes, freeze balanced work lists, and submit one sequential Cook worker."""
import argparse
import copy
import hashlib
import itertools
import json
import math
import re
import subprocess
import getpass
import os
import shlex
import shutil
import time
from pathlib import Path

import config
from hf_data import file_metadata, validate_reference
from watermarks import validate_watermark


TRAIN_DEFAULTS = {
    "epochs": 3.0, "batch_size": 32, "micro_batch_size": 8, "lr": 2e-4,
    "warmup_ratio": 0.03, "weight_decay": 0.0, "optimizer": "adamw", "dtype": "float32",
    "lora_r": 16, "lora_alpha": 32, "lora_dropout": 0.05,
    "lora_targets": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    "max_len": config.MAX_SEQ_LEN, "max_grad_norm": 1.0,
    "global_max_grad_norm": None, "dp_delta": 1e-5, "sampling": "poisson",
}
GEN_DEFAULTS = {"temperature": config.TEMPERATURE, "top_p": config.TOP_P,
                "max_new_tokens": config.MAX_NEW_TOKENS, "batch_size": 64, "seed": 0,
                "n_prompts": None}
DETECT_DEFAULTS = {"budgets": [1000, 5000, 10000, 50000], "z_threshold": 4.0,
                   "min_tokens": 16, "min_answer_tokens": config.MIN_ANSWER_TOKENS,
                   "wrong_keys": [42]}
PERSON_SUBMIT_LOCK = Path.home() / ".dp-radioactivity-submit.lock"


def canonical_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def provenance():
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True,
                                         stderr=subprocess.DEVNULL).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], text=True).strip())
        return {"git_commit": commit, "dirty": dirty}
    except (OSError, subprocess.CalledProcessError):
        return {"git_commit": None, "dirty": None}


def fields(value, allowed, label, required=()):
    if not isinstance(value, dict) or set(value) - set(allowed) or set(required) - set(value):
        raise ValueError(f"{label}: expected fields {', '.join(sorted(allowed))}; "
                         f"required: {', '.join(required)}")


def number(value, label, *, minimum=0, maximum=None, integer=False, strict=False):
    if (type(value) not in ((int,) if integer else (int, float)) or not math.isfinite(value)
            or (value <= minimum if strict else value < minimum)
            or maximum is not None and value > maximum):
        raise ValueError(f"invalid {label}: {value!r}")


def model_ref(value, label, ready):
    fields(value, {"repo_id", "revision"}, label, ("repo_id", "revision"))
    validate_reference({**value, "filename": "config.json"}, allow_placeholders=not ready)
    return {**value, "revision": value["revision"].lower() if not value["revision"].startswith("REPLACE_")
            else value["revision"]}


def data_ref(value, base, ready, deferred=()):
    ref = validate_reference(value, allow_placeholders=not ready)
    if "path" in ref:
        path = Path(ref["path"]).expanduser()
        ref["path"] = str((base / path).resolve() if not path.is_absolute() else path.resolve())
        if ref["path"] not in deferred and not Path(ref["path"]).is_file():
            raise ValueError(f"local input does not exist: {ref['path']}")
    return ref


def content_digest(ref, deferred=()):
    return file_metadata(ref, ref["path"])["sha256"] if "path" in ref and ref["path"] not in deferred else None


def expand_recipe(spec, *, base_dir=".", ready=False):
    """No network calls. ready=True rejects every unresolved HF revision."""
    fields(spec, {"name", "student", "teacher", "datasets", "training_defaults", "training",
                  "seeds", "generation", "detection", "reading_prompts", "validation", "snapshot_epochs", "output_repo_prefix", "output_repo", "results_repo", "preparation"},
           "recipe", ("name", "student", "teacher", "datasets", "training", "seeds", "generation"))
    if not isinstance(spec["name"], str) or not re.fullmatch(r"[A-Za-z0-9_-]+", spec["name"]):
        raise ValueError("name must contain only letters, digits, underscores, and hyphens")
    base = Path(base_dir)
    student = model_ref(spec["student"], "student", ready)
    teacher = model_ref(spec["teacher"], "teacher", ready)
    from prepare_data import describe, deferred_paths
    preparation = describe({**spec, "student": student, "teacher": teacher}, base, ready)
    deferred = deferred_paths(preparation) if preparation else set()
    defaults = spec.get("training_defaults", {})
    fields(defaults, TRAIN_DEFAULTS, "training_defaults")
    defaults = {**TRAIN_DEFAULTS, **defaults}
    for key in ("epochs", "batch_size", "micro_batch_size", "lr", "lora_r", "lora_alpha", "max_len", "max_grad_norm"):
        number(defaults[key], key, strict=True,
               integer=key in {"batch_size", "micro_batch_size", "lora_r", "lora_alpha", "max_len"})
    for key in ("warmup_ratio", "lora_dropout"):
        number(defaults[key], key, maximum=1)
        if defaults[key] == 1:
            raise ValueError(f"{key} must be less than 1")
    number(defaults["weight_decay"], "weight_decay")
    if defaults["global_max_grad_norm"] is not None:
        number(defaults["global_max_grad_norm"], "global_max_grad_norm", strict=True)
    number(defaults["dp_delta"], "dp_delta", strict=True, maximum=1)
    if defaults["dp_delta"] == 1:
        raise ValueError("dp_delta must be less than 1")
    if defaults["optimizer"] != "adamw" or defaults["sampling"] != "poisson" or defaults["dtype"] != "float32":
        raise ValueError("Phase 1 recipes use adamw, poisson sampling, and float32")
    if (not isinstance(defaults["lora_targets"], list) or not defaults["lora_targets"]
            or any(not isinstance(x, str) or not x for x in defaults["lora_targets"])):
        raise ValueError("lora_targets must be a nonempty string list")
    for key in ("epochs", "lr", "warmup_ratio", "weight_decay", "lora_dropout", "max_grad_norm", "dp_delta"):
        defaults[key] = float(defaults[key])
    if preparation and defaults["batch_size"] > preparation["train_size"]:
        raise ValueError("training batch_size exceeds preparation train_size")
    seeds = spec["seeds"]
    if not isinstance(seeds, list) or not seeds:
        raise ValueError("seeds must be a nonempty integer list")
    for seed in seeds:
        number(seed, "seed", integer=True)
    if len(set(seeds)) != len(seeds):
        raise ValueError("duplicate seeds")

    datasets = spec["datasets"]
    if not isinstance(datasets, list) or not datasets:
        raise ValueError("datasets must be a nonempty list")
    normalized_data, names = [], set()
    for dataset in datasets:
        fields(dataset, {"name", "data", "watermark", "fraction"}, "dataset", ("name", "data", "watermark"))
        name = dataset["name"]
        if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", name) or name in names:
            raise ValueError("dataset names must be unique simple labels")
        names.add(name)
        ref = data_ref(dataset["data"], base, ready, deferred)
        wm = validate_watermark(dataset["watermark"])
        if "fraction" in dataset:
            number(dataset["fraction"], "watermarked fraction", maximum=1)
        normalized_data.append((name, ref, wm, dataset.get("fraction")))

    settings = spec["training"]
    if not isinstance(settings, list) or not settings:
        raise ValueError("training must be a nonempty list")
    for setting in settings:
        fields(setting, {"mode", "epsilon", "matched_epsilon"}, "training setting", ("mode",))
        if setting["mode"] not in {"standard", "dp", "clip_only", "noise_only"}:
            raise ValueError(f"unknown training mode {setting['mode']!r}")
        if setting["mode"] != "standard" and defaults["global_max_grad_norm"] is not None:
            raise ValueError("global_max_grad_norm is supported only for standard training")
        if setting["mode"] == "dp":
            number(setting.get("epsilon"), "epsilon", strict=True)
            if "matched_epsilon" in setting:
                raise ValueError("DP setting uses epsilon, not matched_epsilon")
        elif "epsilon" in setting:
            raise ValueError("only full DP uses epsilon; ablations use matched_epsilon")
        if setting["mode"] in {"clip_only", "noise_only"}:
            number(setting.get("matched_epsilon"), "matched_epsilon", strict=True)
        elif "matched_epsilon" in setting:
            raise ValueError("matched_epsilon is for mechanism ablations only")

    fields(spec["generation"], {*GEN_DEFAULTS, "prompts", "intermediate_prompts"}, "generation", ("prompts",))
    gen = {**GEN_DEFAULTS, **spec["generation"]}
    gen["prompts"] = data_ref(gen["prompts"], base, ready, deferred)
    gen["prompts_sha256"] = content_digest(gen["prompts"], deferred)
    for key in ("temperature", "max_new_tokens", "batch_size"):
        number(gen[key], key, strict=True, integer=key != "temperature")
    number(gen["seed"], "generation seed", integer=True)
    number(gen["top_p"], "top_p", strict=True, maximum=1)
    if gen["n_prompts"] is not None:
        number(gen["n_prompts"], "n_prompts", integer=True, strict=True)
        if preparation and gen["n_prompts"] > preparation["evaluation_size"]:
            raise ValueError("generation n_prompts exceeds preparation evaluation_size")
    if "intermediate_prompts" in gen:
        number(gen["intermediate_prompts"], "intermediate_prompts", integer=True, strict=True)
    for key in ("temperature", "top_p"):
        gen[key] = float(gen[key])
    fields(spec.get("detection", {}), DETECT_DEFAULTS, "detection")
    detection = {**DETECT_DEFAULTS, **spec.get("detection", {})}
    for key in ("budgets", "wrong_keys"):
        if not isinstance(detection[key], list) or not detection[key] and key == "budgets":
            raise ValueError(f"{key} must be a list")
        for value in detection[key]:
            number(value, key, integer=True, strict=key == "budgets")
        if len(set(detection[key])) != len(detection[key]):
            raise ValueError(f"duplicate {key}")
    for key in ("min_tokens", "min_answer_tokens"):
        number(detection[key], key, integer=True)
    number(detection["z_threshold"], "z_threshold")
    detection["z_threshold"] = float(detection["z_threshold"])
    detection["budgets"] = sorted(detection["budgets"])
    reading_prompts = spec.get("reading_prompts", 0)
    number(reading_prompts, "reading_prompts", integer=True)
    snapshots = spec.get("snapshot_epochs", [])
    if not isinstance(snapshots, list):
        raise ValueError("snapshot_epochs must be a list")
    for milestone in snapshots:
        number(milestone, "snapshot epoch", strict=True, maximum=defaults["epochs"])
    validation = data_ref(spec["validation"], base, ready, deferred) if spec.get("validation") else None
    output_prefix = spec.get("output_repo_prefix")
    output_repo = spec.get("output_repo")
    results_repo = spec.get("results_repo")
    if results_repo is not None and (not isinstance(results_repo, str) or not re.fullmatch(r"[\w.-]+/[\w.-]+", results_repo)):
        raise ValueError("results_repo must be namespace/repository")
    if results_repo and (output_repo or output_prefix):
        raise ValueError("results_repo cannot be combined with legacy publication settings")
    if output_repo is not None and (not isinstance(output_repo, str)
                                    or not re.fullmatch(r"[\w.-]+/[\w.-]+", output_repo)):
        raise ValueError("output_repo must be namespace/repository")
    if output_prefix and output_repo:
        raise ValueError("choose output_repo for one experiment repository OR output_repo_prefix for per-run repositories")
    if output_prefix is not None and (not isinstance(output_prefix, str)
                                      or not re.fullmatch(r"[\w.-]+/[\w.-]+", output_prefix)):
        raise ValueError("output_repo_prefix must be namespace/repo-prefix")

    runs, seen = [], set()
    for (label, ref, wm, fraction), setting, seed in itertools.product(normalized_data, settings, seeds):
        # Detection key/strength is metadata of the teacher dataset, not student generation bias.
        setting = {k: float(v) if k in {"epsilon", "matched_epsilon"} else v for k, v in setting.items()}
        train = {**copy.deepcopy(defaults), **setting, "seed": seed, "data": ref,
                 "data_sha256": content_digest(ref, deferred), "model": student, "teacher": teacher,
                 "system_prompt": config.SYSTEM_PROMPT, "tokenizer_policy": "same-vocab-and-chat-template-v1"}
        if setting["mode"] == "standard":
            train.pop("dp_delta")
        # Fractions describe already-built input files. Mixing is implemented in Phase 2.
        if fraction is not None:
            train["watermarked_fraction"] = fraction
        if preparation:
            train["preparation_hash"] = canonical_hash(preparation)
        th = canonical_hash(train)
        if th in seen:
            raise ValueError("recipe contains duplicate equivalent training configurations")
        seen.add(th)
        mode_label = setting["mode"] + (f"-eps{setting['epsilon']:g}" if setting["mode"] == "dp" else "")
        run_id = f"student-{mode_label}-r{train['lora_r']}-seed{seed}-{th[:12]}"
        generation = {**copy.deepcopy(gen), "checkpoint": {"training_hash": th, "snapshot": "final"},
                      "model": student, "system_prompt": config.SYSTEM_PROMPT}
        gh = canonical_hash(generation)
        det = {**copy.deepcopy(detection), "watermark": wm, "generation_hash": gh}
        dh = canonical_hash(det)
        runs.append({"schema_version": 1, "run_id": run_id,
                     "label": f"{label}__{mode_label}__seed{seed}", "experiment": spec["name"],
                     "training_hash": th, "training": train, "generation_hash": gh, "generation": generation,
                     "detection_hash": dh, "detection": det,
                     **({"reading_prompts": reading_prompts} if reading_prompts else {}),
                     "validation": validation, "snapshot_epochs": snapshots,
                     "output_repo": f"{output_prefix}-{run_id}" if output_prefix else None,
                     **({"results_repo": results_repo} if results_repo else {}),
                     **({"experiment_repo": output_repo} if output_repo else {}),
                     **({"preparation": preparation} if preparation else {})})
    return sorted(runs, key=lambda r: r["label"])


def write_manifests(runs, directory, code=None):
    """Immutable model identity plus complete plans, including evaluation preferences."""
    def check_pins(value):
        if isinstance(value, dict):
            if "repo_id" in value and "revision" in value:
                model_ref({k: value[k] for k in ("repo_id", "revision")}, "saved input", True)
            for item in value.values():
                check_pins(item)
        elif isinstance(value, list):
            for item in value:
                check_pins(item)

    code = provenance() if code is None else code
    for run in runs:
        check_pins(run)
        if (canonical_hash(run["training"]) != run["training_hash"]
                or canonical_hash(run["generation"]) != run["generation_hash"]
                or canonical_hash(run["detection"]) != run["detection_hash"]):
            raise ValueError("resolved configuration has a modified or invalid identity")
        root = Path(directory) / run["run_id"]
        documents = [(root / "training.json", {"training_hash": run["training_hash"],
                                               "training": run["training"]}),
                     (root / "plans" / f"{canonical_hash(run)}.json", run)]
        for path, document in documents:
            path.parent.mkdir(parents=True, exist_ok=True)
            if path.exists():
                old = json.loads(path.read_text())
                old.pop("provenance", None)
                # Recipe labels/output preferences may differ; never overwrite a saved record.
                if canonical_hash(old.get("training")) != canonical_hash(document.get("training")):
                    raise ValueError(f"configuration collision at {path}")
                for key in ("generation", "detection"):
                    if key in document and canonical_hash(old.get(key)) != canonical_hash(document[key]):
                        raise ValueError(f"evaluation configuration collision at {path}")
                continue
            with path.open("x") as f:
                json.dump({**document, "provenance": code}, f, indent=2, allow_nan=False)
                f.write("\n")


def assigned_entries(plans, shard_index=0, num_shards=1):
    """Sort unique physical training configurations, then distribute round-robin."""
    if num_shards <= 0 or not 0 <= shard_index < num_shards:
        raise ValueError("need num_shards > 0 and 0 <= shard_index < num_shards")
    grouped = {}
    for plan in plans:
        item = grouped.setdefault(plan["training_hash"], {"run_id": plan["run_id"], "training_hash": plan["training_hash"],
                                                         "plans": {}, "snapshot_epochs": set()})
        item["plans"][canonical_hash(plan)] = plan
        item["snapshot_epochs"].update(plan["snapshot_epochs"])
    entries = [{**item, "plans": [p for _, p in sorted(item["plans"].items())],
                "snapshot_epochs": sorted(item["snapshot_epochs"])} for item in grouped.values()]
    entries.sort(key=lambda r: (r["run_id"], r["training_hash"]))
    return entries[shard_index::num_shards]


def make_worklist(specs, runs_root, *, shard_index=0, num_shards=1, seed=None, run_id=None,
                  ready=False, continuation="dependent", wave="default"):
    from pipeline import ROOT, code_files
    plans = []
    for filename in specs:
        path = Path(filename).resolve()
        plans.extend(expand_recipe(json.loads(path.read_text()), base_dir=path.parent, ready=ready))
    plans = [p for p in plans if (seed is None or p["training"]["seed"] == seed)
             and (run_id is None or p["run_id"] == run_id)]
    if not plans:
        raise ValueError("selection matches no runs")
    entries = assigned_entries(plans, shard_index, num_shards)
    if not entries:
        raise ValueError("this shard has no assigned runs")
    experiment_repos = {p.get("experiment_repo") for p in plans}
    if any(experiment_repos):
        if len(experiment_repos) != 1:
            raise ValueError("all submitted plans must use the same experiment output_repo")
        if num_shards != 1 or seed is not None or run_id is not None:
            raise ValueError("experiment output_repo requires the complete unsharded recipe; omit seed/run-id/sharding filters")
        if any(p.get("output_repo") for p in plans):
            raise ValueError("experiment and per-run publication cannot be combined")
    if not re.fullmatch(r"[\w.-]+", wave):
        raise ValueError("wave must be a simple label")
    work = {"schema_version": 1, "repo_root": str(ROOT), "runs_root": str(Path(runs_root).resolve()),
            "sources": sorted({str(Path(s).resolve()) for s in specs}), "shard_index": shard_index,
            "num_shards": num_shards, "entries": entries, "continuation": continuation, "wave": wave,
            "code_files": code_files(), "owner": getpass.getuser()}
    if any(experiment_repos):
        work["experiment_repo"] = next(iter(experiment_repos))
    work["assignment_hash"] = canonical_hash(work)
    return work


def slurm_jobs():
    output = subprocess.check_output(["squeue", "--noheader", "--user", getpass.getuser(),
                                      "--format=%i|%j|%T"], text=True, stderr=subprocess.STDOUT)
    return [line.split("|", 2) for line in output.strip().splitlines() if line.strip()]


def check_storage(path):
    """Cook recovery belongs in persistent home, never /tmp or node-local scratch."""
    path = Path(path).resolve()
    if not path.is_relative_to(Path.home().resolve()):
        raise ValueError("Cook work lists and recovery must be under persistent home storage")
    path.mkdir(parents=True, exist_ok=True)
    if not os.access(path, os.W_OK) or shutil.disk_usage(path).free < 1024 ** 3:
        raise ValueError("persistent run storage is unwritable or has less than 1 GiB free; check quota too")


def check_proof(path, mode):
    from pipeline import code_files
    proof = json.loads(Path(path).read_text()) if path else {}
    if (proof.get("state") != "passed" or proof.get("continuation") != mode
            or proof.get("owner") != getpass.getuser() or proof.get("code_files") != code_files()
            or not proof.get("signal_observed") or not proof.get("checkpoint_resume_verified")
            or not proof.get("cuda") or not proof.get("continuation_observed") or not proof.get("duplicate_prevention_verified")):
        raise ValueError("automatic continuation requires a passed opt-in Cook smoke proof for this mode/account/code")
    if proof.get("cluster") != slurm_cluster():
        raise ValueError("Cook smoke proof belongs to a different Slurm cluster")
    return proof


def slurm_cluster():
    output = subprocess.check_output(["scontrol", "show", "config"], text=True, stderr=subprocess.STDOUT)
    match = re.search(r"^ClusterName\s*=\s*(\S+)", output, re.MULTILINE)
    if not match:
        raise ValueError("cannot determine Slurm ClusterName for smoke proof")
    return match.group(1)


def submit_work(args):
    from pipeline import atomic_json, check_cache_presence, locked, sbatch_command, accepted_job
    mode = args.continuation
    if mode == "auto":
        proof = json.loads(Path(args.cook_proof).read_text()) if args.cook_proof else {}
        mode = proof.get("continuation", "dependent")
        if mode not in {"dependent", "requeue"}:
            raise ValueError("proof has no supported continuation mode")
    work = make_worklist(args.specs, args.runs_root, shard_index=args.shard_index, num_shards=args.num_shards,
                         seed=args.seed, run_id=args.run_id, ready=not args.dry_run or args.check_caches,
                         continuation=mode, wave=args.wave)
    worker = Path(work["runs_root"]) / "workers" / work["assignment_hash"]
    worklist = worker / "worklist.json"
    command = sbatch_command(work, worklist, retry_failed=args.retry_failed)
    print(f"{len(work['entries'])} assigned training runs; one active worker, one node, one GPU, one task; sequential runs")
    for entry in work["entries"]:
        print(f"  {entry['run_id']} ({len(entry['plans'])} evaluation plan(s))")
    print(shlex.join(command))
    if args.check_caches or not args.dry_run:
        check_cache_presence(work["entries"], persistent=not args.dry_run)
    if args.dry_run:
        print("DRY RUN: no files or jobs created. Preview permits unresolved pins; --check-caches requires real cached inputs.")
        if mode != "none":
            print(f"Continuation {mode}: requires a passed --cook-proof before actual submission.")
        return work
    check_storage(work["runs_root"])
    check_storage(work["repo_root"])
    if mode != "none":
        check_proof(args.cook_proof, mode)
    for program in ("sbatch", "squeue", "scontrol"):
        if shutil.which(program) is None:
            raise ValueError(f"Slurm command unavailable: {program}")
    # One registry lock covers the check/accept window across all this person's assignments.
    with locked(PERSON_SUBMIT_LOCK), locked(Path(work["runs_root"]) / "workers" / ".submit.lock"):
        active = slurm_jobs()
        if len(active) >= args.max_active_jobs:
            raise ValueError(f"this person already has {len(active)} active/pending Slurm job(s): {active}; wait or cancel them, "
                             f"or raise --max-active-jobs (now {args.max_active_jobs}) if the cluster allows more GPUs at once")
        # An uncertain sbatch may have accepted a job even if its response was lost.
        for receipt in (Path(work["runs_root"]) / "workers").glob("*/submission.json"):
            if json.loads(receipt.read_text()).get("state") == "requesting":
                raise ValueError(f"unconfirmed submission {receipt}; reconcile squeue before retrying")
        # Corpus fingerprints/validation are captured once by the allocated worker.
        work["inputs"] = None
        work["worklist_hash"] = canonical_hash(work)
        if worklist.exists():
            if json.loads(worklist.read_text()) != work:
                raise ValueError("frozen assignment differs; use a new --wave instead of overwriting active work")
        else:
            atomic_json(worklist, work)
        receipt_path = worker / "submission.json"
        receipt = {"state": "requesting", "command": command, "submitted_at": time.time()}
        atomic_json(receipt_path, receipt)
        # Keep 'requesting' on failures: exactly-once sbatch cannot be assumed after a lost response.
        job = accepted_job(subprocess.check_output(command, text=True, stderr=subprocess.STDOUT))
        receipt.update(state="accepted", job_id=job)
        atomic_json(receipt_path, receipt)
        print(f"Slurm accepted job {job}; frozen work list: {worklist}. You may close the laptop.")
        return receipt


def status_work(args):
    from pipeline import read_json
    sources = {str(Path(s).resolve()) for s in args.specs}
    found = []
    for path in sorted((Path(args.runs_root) / "workers").glob("*/worklist.json")):
        work = read_json(path)
        if sources and not sources.intersection(work["sources"]):
            continue
        state = read_json(path.parent / "status.json", {"state": "not_started", "runs": {}})
        receipt = read_json(path.parent / "submission.json", {})
        print(f"{work['assignment_hash'][:12]} shard {work.get('shard_index', 0)}/{work.get('num_shards', 1)} "
              f"job={state.get('job_id') or receipt.get('job_id', '-')} recorded_state={state['state']} "
              f"{state.get('current_run') or ''} {state.get('operation') or ''}")
        for entry in work["entries"]:
            item = state["runs"].get(entry["training_hash"], {})
            print(f"  {entry['run_id']}: {item.get('state', 'pending')}")
            if item.get("last_error"):
                print(f"    {item['last_error']}")
            for command in item.get("pending_uploads", []):
                print(f"    pending: {command}")
        for command in state.get("pending_uploads", []):
            print(f"  experiment upload pending: {command}")
        if state.get("experiment_upload"):
            print(f"  experiment HF commit: {state['experiment_upload'].get('commit_url')}")
        found.append(state)
    if not found:
        print("No frozen workers found for these recipe paths.")
    if args.slurm:
        print(slurm_jobs())
    return found


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    from study_data import add_prepare_parser
    from study_results import add_aggregate_parser
    add_prepare_parser(commands)
    add_aggregate_parser(commands)
    load = commands.add_parser("load", help="download pinned inputs only; no corpus parsing or model/tokenizer execution")
    load.add_argument("spec", help="source recipe; all experiment choices come from this JSON and --set")
    load.add_argument("--out", help="write an immutable resolved recipe with exact HF revisions")
    load.add_argument("--set", action="append", default=[], dest="overrides", metavar="PATH=VALUE",
                      help="override any recipe field before loading, e.g. training_defaults.epochs=1 or seeds=[0]")
    expand = commands.add_parser("expand", help="preview concrete runs; no training or Slurm submission")
    expand.add_argument("spec")
    expand.add_argument("--seed", type=int)
    expand.add_argument("--run-id")
    expand.add_argument("--write-manifests", metavar="DIRECTORY")
    expand.add_argument("--validate-inputs", action="store_true",
                        help="reject unresolved revisions; does not download or verify remote access")
    submit = commands.add_parser("submit", help="freeze and submit one sequential one-GPU worker")
    submit.add_argument("specs", nargs="+")
    submit.add_argument("--shard-index", type=int, default=0)
    submit.add_argument("--num-shards", type=int, default=1)
    submit.add_argument("--seed", type=int)
    submit.add_argument("--run-id")
    submit.add_argument("--runs-root", default="runs")
    submit.add_argument("--wave", default="default", help="new label for intentionally changed frozen inputs")
    submit.add_argument("--dry-run", action="store_true")
    submit.add_argument("--check-caches", action="store_true", help="cache/package checks even in dry run")
    submit.add_argument("--continuation", choices=["auto", "requeue", "dependent", "none"], default="auto")
    submit.add_argument("--cook-proof", help="passed short Cook smoke receipt for this code/account/mode")
    submit.add_argument("--retry-failed", action="store_true", help="explicit one-time retry of failed runs")
    submit.add_argument("--max-active-jobs", type=int, default=1,
                        help="refuse to submit if you already have this many Slurm jobs (default 1: one worker at a time); "
                             "raise it to run several workers, e.g. one per shard, on different GPUs at once")
    submit.add_argument("--parallel", action="store_true", help="submit one independent one-GPU worker per selected configuration")
    status = commands.add_parser("status", help="brief frozen worker status; no coordinator")
    status.add_argument("specs", nargs="*")
    status.add_argument("--runs-root", default="runs")
    status.add_argument("--slurm", action="store_true")
    args = parser.parse_args(argv)
    try:
        if args.command == "prepare":
            from study_data import submit_preparation
            return submit_preparation(args)
        if args.command == "aggregate":
            from study_results import aggregate_remote
            return aggregate_remote(args)
        if args.command == "load":
            if os.environ.get("SLURM_JOB_ID"):
                raise ValueError("run download-only load on the login node before submission, not inside a compute job")
            from prepare_data import load_recipe
            return load_recipe(args.spec, args.out, args.overrides)
        if args.command == "submit":
            if args.parallel:
                if args.run_id or args.num_shards != 1 or args.shard_index != 0:
                    raise ValueError("--parallel selects configurations itself; omit run-id and shard options")
                plans = []
                for filename in args.specs:
                    path = Path(filename).resolve()
                    plans += expand_recipe(json.loads(path.read_text()), base_dir=path.parent, ready=not args.dry_run)
                ids = sorted({p["run_id"] for p in plans if args.seed is None or p["training"]["seed"] == args.seed})
                if not ids:
                    raise ValueError("selection matches no runs")
                if not args.dry_run and len(ids) > args.max_active_jobs:
                    raise ValueError(f"--parallel needs room for {len(ids)} jobs; set --max-active-jobs accordingly")
                receipts = []
                for run_id in ids:
                    selected = copy.copy(args)
                    selected.run_id = run_id
                    receipts.append(submit_work(selected))
                return receipts
            return submit_work(args)
        if args.command == "status":
            return status_work(args)
        path = Path(args.spec)
        runs = expand_recipe(json.loads(path.read_text()), base_dir=path.resolve().parent,
                             ready=args.validate_inputs or bool(args.write_manifests))
        runs = [r for r in runs if (args.seed is None or r["training"]["seed"] == args.seed)
                and (args.run_id is None or r["run_id"] == args.run_id)]
        if not runs:
            raise ValueError("selection matches no runs")
        print(f"{len(runs)} training runs (counts follow recipe lists; no fixed run limit)")
        print("Expansion plans only; execute individual training configurations with student.train.")
        for run in runs:
            print(f"{run['run_id']}  {run['label']}  generation={run['generation_hash'][:12]} "
                  f"detection={run['detection_hash'][:12]}")
        print(f"{sum(len(r['snapshot_epochs']) for r in runs)} requested intermediate snapshots")
        for description in {canonical_hash(r["preparation"]): r["preparation"] for r in runs if r.get("preparation")}.values():
            print(f"Allocated preparation stage: {description['kind']} -> {description['output_dir']}")
        if not args.validate_inputs and not args.write_manifests:
            print("Preview allows REPLACE_* revisions; use --validate-inputs before saving/execution.")
        if args.write_manifests:
            write_manifests(runs, args.write_manifests)
            print(f"Saved immutable configurations under {args.write_manifests}")
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
