"""Evaluate saved adapters and complete answers; no training or job submission."""
import argparse
import fcntl
import json
import math
import statistics
from contextlib import ExitStack
from pathlib import Path

import config
from detect import detection_report, ordered_answers
from experiments import DETECT_DEFAULTS, GEN_DEFAULTS, canonical_hash, provenance
from hf_data import (check_disjoint, complete_generations, load_jsonl,
                     reference)
from student import generate as generation
from student.train import atomic_json, encode_examples, validation_nll
from teacher.filter import too_repetitive
from watermarks import from_run_config


def answer_diagnostics(rows):
    """Use full stored answers, irrespective of detector prefixes or filters."""
    return {"n_answers": len(rows),
            "mean_answer_tokens": statistics.mean(len(r["token_ids"]) for r in rows),
            "eos_completion_rate": statistics.mean(r["finished_with_eos"] for r in rows),
            "truncation_rate": statistics.mean(r.get("truncated_at_limit", not r["finished_with_eos"]) for r in rows),
            "pad_stop_rate": statistics.mean(r.get("stop_reason") == "pad" for r in rows),
            "repetition_rate": statistics.mean(too_repetitive(r["answer"]) for r in rows),
            "raw_generated_tokens": sum(len(r["token_ids"]) for r in rows)}


def capability_evaluation():
    return {"status": "unconfigured", "reason": "No substantive capability benchmark or scoring protocol selected. "
            "Reference NLL and output diagnostics do not establish retained task capability."}


def select_rows(rows, pool, count):
    ids = {r["question_id"] for r in pool[:count]}
    selected = [r for r in rows if r["question_id"] in ids]
    if len(selected) != len(ids):
        raise ValueError("generation collection is incomplete for the requested question prefix")
    return ordered_answers(selected)


def compatible_control(cfg, control):
    left, right = cfg["generation_input"], control["generation_input"]
    if (left["sampling"] != right["sampling"] or left["prompts_source"] != right["prompts_source"]
            or left["model"] != right["model"]
            or left["system_prompt"] != right["system_prompt"] or cfg["vocab_size"] != control["vocab_size"]):
        raise ValueError("clean controls must use the same prompt source, tokenizer vocabulary size, and sampling")
    if control["target"]["model_role"] not in {"base", "clean"}:
        raise ValueError("control is not an original base or clean-distilled student")


def evaluate_target(args, label, index, locks):
    """The untrained student's collection is shared by every worker of a runs root: a worker that finds it being written
    waits for the writer (generation.acquire) and lets go of its lock as soon as its own base analysis is done,
    instead of holding it until all targets of this run are evaluated."""
    if label != "base":
        return _evaluate_target(args, label, index, locks)
    with ExitStack() as own:
        return _evaluate_target(args, label, index, own)


def _evaluate_target(args, label, index, locks):
    cfg = json.loads((Path(args.train_run) / "config.json").read_text())
    kwargs = {key: getattr(args, key) for key in GEN_DEFAULTS if key != "n_prompts"}
    gargs = argparse.Namespace(train_run=args.train_run, snapshot="final" if label == "base" else label,
                               base_only=label == "base", prompts=args.prompts, prompts_revision=None,
                               prompts_filename="eval_heldout.jsonl", n_prompts=None, out_dir=None, **kwargs)
    prepared = list(generation.prepare_generation(gargs))
    _, adapter, target, pool, _, gen_cfg = prepared
    wanted = args.n_prompts or len(pool)
    if wanted > len(pool):
        raise ValueError("requested question count exceeds available questions")
    if label not in {"base", "final"}:
        wanted = min(wanted, args.intermediate_prompts)
    gargs.n_prompts = wanted
    prepared[4], gen_cfg["n_prompts"] = wanted, wanted
    if label == "base":
        out = Path(args.base_dir or Path(args.train_run).resolve().parent / "base-evaluations") / gen_cfg["generation_hash"]
    else:
        out = Path(args.train_run) / "evaluations" / label / gen_cfg["generation_hash"]
    gargs.out_dir = str(out)
    if not args.skip_generation:
        generation.generate(gargs, tuple(prepared))
    handle = locks.enter_context((out / ".analysis.lock").open("a"))
    generation.acquire(handle, out, generation.BASE_LOCK_WAIT if label == "base" else 0)
    existing_cfg, all_rows = complete_generations(out)
    if existing_cfg["generation_hash"] != gen_cfg["generation_hash"]:
        raise ValueError("saved generations have a different identity")
    rows = select_rows(all_rows, pool, wanted)
    validation_input = args.validation or cfg.get("sources", {}).get("validation", {}).get("reference")
    if validation_input is None:
        raise ValueError("supply a clean --validation reference")
    validation_ref = reference(validation_input)
    validation_rows, validation_source = load_jsonl(validation_ref, ("question_id", "question", "answer"))
    splits = {"validation": validation_rows, "evaluation": pool}
    if cfg.get("sources", {}).get("training"):
        train_rows, _ = load_jsonl(cfg["sources"]["training"]["reference"])
        splits["training"] = train_rows
    check_disjoint(splits)
    validation_hash = canonical_hash(validation_source)
    control_data, control_identity = [], []
    for directory in args.clean_control:
        control_cfg, control_rows = complete_generations(directory)
        compatible_control(gen_cfg, control_cfg)
        if control_cfg["generation_hash"] in {c["generation_hash"] for c in control_identity}:
            continue
        control_rows = select_rows(control_rows, pool, wanted)
        control_data.append((control_cfg, control_rows))
        control_identity.append({"generation_hash": control_cfg["generation_hash"],
                                 "data_sha256": canonical_hash(control_rows), "model_role": control_cfg["target"]["model_role"]})
    wm = from_run_config(cfg["teacher"])
    settings = {"budgets": sorted(set(args.budgets)), "wrong_keys": args.wrong_keys,
                "order_seeds": args.order_seeds, "min_tokens": args.min_tokens,
                "min_answer_tokens": args.min_answer_tokens, "threshold": args.z_threshold}
    analysis_input = {"target": label, "generation_hash": gen_cfg["generation_hash"], "selected_answers_sha256": canonical_hash(rows),
                      "validation_hash": validation_hash, "detector": {"watermark": wm, **settings},
                      "controls": control_identity, "utility_version": 1, "capability_protocol": None}
    evaluation_hash = canonical_hash(analysis_input)
    summary_path = out / "analyses" / evaluation_hash / "summary.json"
    if summary_path.exists():
        summary = json.loads(summary_path.read_text())
        if summary.get("evaluation_input") != analysis_input or summary.get("status") != "complete":
            raise ValueError("existing evaluation summary is incomplete or inconsistent")
    else:
        nll = None
        origin = None
        if (target.get("validation_hash") == validation_hash and target.get("validation_nll") is not None
                and cfg.get("scientific_config", {}).get("system_prompt") == config.SYSTEM_PROMPT):
            nll, origin = target["validation_nll"], "snapshot"
        else:
            for previous in sorted((out / "analyses").glob("*/summary.json")):
                saved = json.loads(previous.read_text())
                utility = saved.get("utility", {})
                if saved.get("status") == "complete" and utility.get("validation_hash") == validation_hash:
                    nll, origin = utility.get("clean_reference_nll"), "previous_evaluation"
                    if nll is not None:
                        break
        if nll is None:
            model, tok, device = generation.load_target_model(cfg, adapter)
            examples = encode_examples(validation_rows, tok, cfg.get("max_len", config.MAX_SEQ_LEN), reference_answers=True)
            nll = validation_nll(model, examples, tok.pad_token_id, device, args.validation_batch_size)
            del model
            origin = "computed"
        report = detection_report(rows, wm, gen_cfg["vocab_size"], **settings)
        controls = []
        for control_cfg, control_rows in control_data:
            controls.append({"generation_hash": control_cfg["generation_hash"],
                             "model_role": control_cfg["target"]["model_role"],
                             "checkpoint": control_cfg["target"],
                             "generation_input": control_cfg["generation_input"],
                             "training_data": control_cfg.get("training_data"),
                             "evidence": detection_report(control_rows, wm, gen_cfg["vocab_size"], **settings)})
        false_positives = []
        for budget in settings["budgets"]:
            values = [next(c for c in control["evidence"]["keys"][0]["curves"] if c["budget"] == budget)
                      for control in controls]
            values = [v for v in values if v["status"] == "complete"]
            false_positives.append({"budget": budget, "n_control_collections": len(values),
                                    "fraction_detected": statistics.mean(v["detected"] for v in values) if values else None})
        role = target["model_role"]
        summary = {"schema_version": 1, "status": "complete", "evaluation_hash": evaluation_hash,
                   "evaluation_input": analysis_input, "generation_hash": gen_cfg["generation_hash"],
                   "generation_dir": str(out.resolve()), "model_role": role, "checkpoint": target,
                   "training_hash": None if label == "base" else cfg.get("training_hash"),
                   "execution_hash": None if label == "base" else cfg.get("execution_hash"),
                   "training_seed": None if label == "base" else cfg["seed"],
                   "mode": "base" if label == "base" else cfg.get("mode", "standard"),
                   "target_epsilon": None if label == "base" else cfg.get("epsilon"),
                   "actual_epsilon": target.get("epsilon"), "evidence": report,
                   "question_ids_hash": canonical_hash([r["question_id"] for r in ordered_answers(rows)]),
                   "clean_controls": controls, "empirical_false_positives": false_positives,
                   "threshold_policy": "fixed, not fitted to final evaluation; budgets/orderings are correlated",
                   "utility": {"validation_hash": validation_hash, "reference_source": validation_source,
                               "clean_reference_nll": nll, "nll_origin": origin,
                               "nll_protocol": "token-weighted answer-only clean-reference NLL, including EOS, truncated at training max_len",
                               "max_len": cfg.get("max_len", config.MAX_SEQ_LEN),
                               "diagnostics": answer_diagnostics(rows), "capability": capability_evaluation()},
                   "scientific_utility_gate": "unconfigured", "code": provenance()}
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        atomic_json(summary_path, summary)
    entry = {"target": label, "generation_hash": gen_cfg["generation_hash"], "evaluation_hash": evaluation_hash,
             "generation_dir": str(out.resolve()), "summary_path": str(summary_path.resolve())}
    if args.reading_prompts:
        from reading_mode import evaluate as evaluate_reading
        entry["reading_mode"] = evaluate_reading(cfg, adapter, target, out, wm, n_prompts=args.reading_prompts,
                                                budgets=args.budgets, wrong_keys=args.wrong_keys)
    else:
        previous = next((e for e in index["evaluations"] if e["evaluation_hash"] == evaluation_hash), {})
        if "reading_mode" in previous:
            entry["reading_mode"] = previous["reading_mode"]
    index["evaluations"] = [e for e in index["evaluations"] if e["evaluation_hash"] != evaluation_hash] + [entry]
    atomic_json(Path(args.train_run) / "evaluation_index.json", index)
    print(f"{label}: {summary_path}; capability evaluator unconfigured", flush=True)
    return {**summary, **({"reading_mode": entry["reading_mode"]} if "reading_mode" in entry else {})}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train-run", required=True)
    p.add_argument("--manifest", help="optional resolved Phase 1 plan")
    p.add_argument("--snapshots", nargs="+", default=["final"], help="final, snapshot names, or all")
    p.add_argument("--no-base", action="store_true")
    p.add_argument("--base-dir", help="explicit shared base collection parent; default: beside training run")
    p.add_argument("--prompts", help="pinned reference JSON or local questions; default: training evaluation reference")
    p.add_argument("--validation", help="clean references; default: training validation reference")
    p.add_argument("--n-prompts", type=int)
    p.add_argument("--intermediate-prompts", type=int, default=128)
    for key, default in GEN_DEFAULTS.items():
        if key != "n_prompts":
            p.add_argument("--" + key.replace("_", "-"), type=int if type(default) is int else float, default=default)
    p.add_argument("--budgets", nargs="+", type=int, default=DETECT_DEFAULTS["budgets"])
    p.add_argument("--wrong-keys", nargs="*", type=int, default=DETECT_DEFAULTS["wrong_keys"])
    p.add_argument("--order-seeds", nargs="*", type=int, default=[0, 1, 2, 3, 4])
    p.add_argument("--min-tokens", type=int, default=DETECT_DEFAULTS["min_tokens"])
    p.add_argument("--min-answer-tokens", type=int, default=DETECT_DEFAULTS["min_answer_tokens"])
    p.add_argument("--z-threshold", type=float, default=DETECT_DEFAULTS["z_threshold"])
    p.add_argument("--clean-control", nargs="*", default=[], help="completed base/clean generation directories")
    p.add_argument("--validation-batch-size", type=int, default=8)
    p.add_argument("--skip-generation", action="store_true", help="reuse complete collections, e.g. new detector budgets")
    p.add_argument("--reading-prompts", type=int, default=0,
                   help="run reading mode on this many teacher training answers; zero disables it")
    p.add_argument("--upload", action="store_true", help="explicitly publish completed artifacts after evaluation")
    p.add_argument("--repo", help="private HF model output repo, required with --upload")
    known, _ = p.parse_known_args(argv)
    if known.manifest:
        plan = json.loads(Path(known.manifest).read_text())
        cfg = json.loads((Path(known.train_run) / "config.json").read_text())
        if plan["training_hash"] != cfg["training_hash"]:
            p.error("manifest describes a different trained model")
        values = {k: v for k, v in plan["generation"].items() if k in GEN_DEFAULTS or k in {"prompts", "intermediate_prompts"}}
        values["validation"] = plan.get("validation")
        values["reading_prompts"] = plan.get("reading_prompts", 0)
        values.update({"z_threshold" if k == "z_threshold" else k: v for k, v in plan.get("detection", {}).items()
                       if k in {"budgets", "wrong_keys", "min_tokens", "min_answer_tokens", "z_threshold"}})
        p.set_defaults(**values)
    args = p.parse_args(argv)
    if (args.n_prompts is not None and args.n_prompts <= 0 or args.intermediate_prompts <= 0
            or args.validation_batch_size <= 0 or args.batch_size <= 0 or args.max_new_tokens <= 0
            or args.seed < 0 or not math.isfinite(args.temperature) or args.temperature <= 0
            or not 0 < args.top_p <= 1 or not math.isfinite(args.z_threshold)
            or args.min_tokens < 0 or args.min_answer_tokens < 0 or args.reading_prompts < 0
            or any(n <= 0 for n in args.budgets)):
        p.error("invalid evaluation settings")
    if args.upload and not args.repo:
        p.error("--upload requires --repo")
    return args


def main(argv=None):
    args = parse_args(argv)
    run = Path(args.train_run)
    with (run / ".evaluation.lock").open("a") as lock, ExitStack() as locks:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError("another evaluation is already writing this training run")
        from detect import teacher_detection
        teacher_detection(run, budgets=args.budgets, wrong_keys=args.wrong_keys, order_seeds=args.order_seeds,
                          min_tokens=args.min_tokens, min_answer_tokens=args.min_answer_tokens,
                          threshold=args.z_threshold)
        if args.snapshots == ["all"]:
            args.snapshots = [p.name for p in sorted((run / "snapshots").glob("*")) if (p / "metadata.json").is_file()] + ["final"]
        labels = (["base"] if not args.no_base else []) + args.snapshots
        if len(set(labels)) != len(labels) or not labels:
            raise ValueError("snapshot targets must be nonempty and unique")
        index_path = run / "evaluation_index.json"
        index = json.loads(index_path.read_text()) if index_path.exists() else {"schema_version": 1, "evaluations": []}
        summaries = [evaluate_target(args, label, index, locks) for label in labels]
    if args.upload:
        from upload import main as upload_main
        upload_main([str(run), "--repo", args.repo])
    return summaries


if __name__ == "__main__":
    main()
