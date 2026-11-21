"""Combine completed evaluations into one CSV; no model loading or network calls."""
import argparse
import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path

from experiments import canonical_hash, expand_recipe
from hf_data import complete_generations, teacher_detection_result


def local_path(run, value):
    path = Path(value)
    return path if path.is_absolute() else Path(run) / path


def collect_run(run):
    run = Path(run)
    cfg = json.loads((run / "config.json").read_text())
    teacher_report = teacher_detection_result(run, cfg)
    index_path = run / "evaluation_index.json"
    if not index_path.exists():
        missing = [{"record_type": "missing", "status": "missing_evaluation", "run_dir": str(run),
                    "training_hash": cfg.get("training_hash")}]
        if not (run / "DONE").exists():
            missing.append({"record_type": "missing", "status": "training_incomplete", "run_dir": str(run)})
        return missing
    index = json.loads(index_path.read_text())
    receipt = json.loads((run / "upload_receipt.json").read_text()) if (run / "upload_receipt.json").exists() else {}
    output = []
    if not any(e["target"] == "final" for e in index["evaluations"]):
        output.append({"record_type": "missing", "status": "missing_final_evaluation", "run_dir": str(run)})
    for entry in index["evaluations"]:
        try:
            summary = json.loads(local_path(run, entry["summary_path"]).read_text())
            if (summary["status"] != "complete" or summary["evaluation_hash"] != entry["evaluation_hash"]
                    or canonical_hash(summary["evaluation_input"]) != entry["evaluation_hash"]):
                raise ValueError("incomplete or inconsistent evaluation summary")
            gen, answers = complete_generations(local_path(run, entry["generation_dir"]))
            if gen["generation_hash"] != summary["generation_hash"] or entry["generation_hash"] != gen["generation_hash"]:
                raise ValueError("generation identity differs from evaluation")
            if summary["model_role"] != "base" and summary["training_hash"] != cfg["training_hash"]:
                raise ValueError("evaluation belongs to a different training run")
            selected = sorted(answers, key=lambda r: r["prompt_index"])[:summary["evidence"]["n_answers"]]
            if canonical_hash(selected) != summary["evaluation_input"]["selected_answers_sha256"]:
                raise ValueError("evaluation answers have changed")
            if "reading_mode" in entry:
                from reading_mode import validate_report
                report = entry["reading_mode"]
                validate_report(report, cfg, gen["target"]["checkpoint_hash"],
                                summary["evaluation_input"]["detector"])
                for key_result in report["keys"]:
                    for curve in [*key_result["curves"], key_result["full_pool"]]:
                        output.append({"record_type": "reading_mode", "detector_method": "kgw_reading_mode_v1",
                                       "run_dir": str(run), "mode": summary["mode"], "checkpoint": entry["target"],
                                       "model_role": summary["model_role"], "training_hash": summary["training_hash"],
                                       "training_seed": summary["training_seed"], "target_epsilon": summary["target_epsilon"],
                                       "actual_epsilon": summary["actual_epsilon"],
                                       "analysis_hash": report["analysis_hash"], "probe_role": "training_examples",
                                       "n_probe_answers": report["n_answers"],
                                       "alpha": report["analysis_input"]["alpha"],
                                       "key_role": key_result["key_role"], "key": key_result["key"],
                                       "reading_scope": "full_pool" if curve["budget"] is None else "budget",
                                       **curve})
            utility = summary["utility"]
            protocol = {k: v for k, v in gen["generation_input"].items() if k != "checkpoint_hash"}
            scientific = {k: v for k, v in cfg.get("scientific_config", cfg).items()
                          if k not in {"seed", "run_dir", "manifest", "training_hash", "execution_hash", "code", "git_commit",
                                       "sources", "validation", "eval_prompts", "snapshot_epochs", "snapshot_steps"}}
            for key in summary["evidence"]["keys"]:
                sensitivity = {v["budget"]: v for v in key["order_sensitivity"]}
                for curve in key["curves"]:
                    group = {"training": scientific if summary["model_role"] != "base" else "base",
                             "generation_protocol": protocol, "snapshot": summary["checkpoint"]["label"],
                             "question_ids": summary["question_ids_hash"], "validation": utility["validation_hash"],
                             "watermark": summary["evidence"]["watermark"], "key": key["key"],
                             "key_role": key["key_role"], "budget": curve["budget"],
                             "threshold": curve["threshold"], "min_tokens": summary["evidence"]["min_tokens"],
                             "min_answer_tokens": summary["evidence"]["min_answer_tokens"],
                             "order_seeds": summary["evaluation_input"]["detector"]["order_seeds"],
                             "controls": summary["evaluation_input"]["controls"]}
                    record = {"record_type": "individual", "detector_method": "generated_answer_kgw",
                              "status": curve["status"], "run_dir": str(run),
                              "training_hash": summary["training_hash"], "generation_hash": summary["generation_hash"],
                              "evaluation_hash": summary["evaluation_hash"], "checkpoint_hash": summary["checkpoint"]["checkpoint_hash"],
                              "order_seeds": json.dumps(summary["evaluation_input"]["detector"]["order_seeds"]),
                              "detector_watermark": json.dumps(summary["evidence"]["watermark"], sort_keys=True),
                              "evidence_unit": summary["evidence"]["evidence_unit"],
                              "min_tokens": summary["evidence"]["min_tokens"],
                              "min_answer_tokens": summary["evidence"]["min_answer_tokens"],
                              "generation_protocol": json.dumps(protocol, sort_keys=True),
                              "checkpoint": summary["checkpoint"]["label"], "step": summary["checkpoint"].get("step"),
                              "mode": summary["mode"], "model_role": summary["model_role"],
                              "training_seed": summary["training_seed"], "target_epsilon": summary["target_epsilon"],
                              "actual_epsilon": summary["actual_epsilon"], "key_role": key["key_role"], "key": key["key"],
                              **curve, "clean_reference_nll": utility["clean_reference_nll"],
                              **utility["diagnostics"], "capability_status": utility["capability"]["status"],
                              "order_z_mean": sensitivity[curve["budget"]]["z_mean"],
                              "order_z_sd": sensitivity[curve["budget"]]["z_sd"],
                              "order_fraction_detected": sensitivity[curve["budget"]]["fraction_detected_over_orderings"],
                              "hf_repo": receipt.get("repo") if summary["evaluation_hash"] in receipt.get("evaluation_hashes", []) else None,
                              "hf_commit": receipt.get("commit_oid") if summary["evaluation_hash"] in receipt.get("evaluation_hashes", []) else None,
                              "data_source": json.dumps(cfg.get("sources", {}).get("training"), sort_keys=True),
                              "preparation_provenance": json.dumps(cfg.get("preparation"), sort_keys=True),
                              "validation_source": json.dumps(utility["reference_source"], sort_keys=True),
                              "group_hash": canonical_hash(group),
                              "_collection_sha": summary["evaluation_input"]["selected_answers_sha256"]}
                    fpr = next(c for c in summary["empirical_false_positives"] if c["budget"] == curve["budget"])
                    record.update(clean_control_count=fpr["n_control_collections"], empirical_false_positive_fraction=fpr["fraction_detected"])
                    record["teacher_detection_status"] = "not_recorded"
                    if teacher_report:
                        teacher_key = next((k for k in teacher_report["evidence"]["keys"] if k["key_role"] == key["key_role"] and k["key"] == key["key"]), None)
                        teacher_curve = next((c for c in teacher_key["curves"] if c["budget"] == curve["budget"]), None) if teacher_key else None
                        if teacher_curve:
                            record.update(teacher_detection_status=teacher_curve["status"], teacher_z=teacher_curve["z"],
                                          teacher_detected=teacher_curve["detected"], teacher_eligible_events=teacher_curve["eligible_events"],
                                          teacher_training_sha256=teacher_report["analysis_input"]["training_source"]["sha256"])
                    output.append(record)
        except (OSError, ValueError, KeyError) as exc:
            output.append({"record_type": "failed", "status": "invalid_evaluation", "run_dir": str(run), "error": str(exc)})
    if not (run / "DONE").exists():
        output.append({"record_type": "missing", "status": "training_incomplete", "run_dir": str(run),
                       "training_hash": cfg.get("training_hash")})
    return output


def summarize(records):
    """Deduplicate reused physical models; never count question permutations as seeds."""
    unique, reading, extra = {}, {}, []
    for row in records:
        if row["record_type"] == "reading_mode":
            identity = (row["analysis_hash"], row["key_role"], row["key"], row["budget"])
            reading.setdefault(identity, row)
            continue
        if row["record_type"] != "individual":
            extra.append(row)
            continue
        identity = (row["checkpoint_hash"], row["generation_hash"], row["group_hash"])
        if identity in unique and unique[identity]["_collection_sha"] != row["_collection_sha"]:
            raise ValueError("same model/generation identity has conflicting answer collections")
        unique[identity] = row
    individuals = list(unique.values())
    groups = defaultdict(list)
    for row in individuals:
        if row["status"] == "complete":
            groups[row["group_hash"]].append(row)
    for group_hash, rows in groups.items():
        if rows[0]["model_role"] == "base":
            continue  # One original model is not 24 independent training runs.
        seeds = [r["training_seed"] for r in rows]
        if len(set(seeds)) != len(seeds):
            extra.append({"record_type": "failed", "status": "duplicate_training_seed", "group_hash": group_hash,
                          "error": "different model artifacts for the same training seed; excluded from seed statistics"})
            continue
        result = {"record_type": "training_seed_summary", "status": "complete", "group_hash": group_hash,
                  "n_training_seeds": len(seeds), "training_seeds": json.dumps(sorted(seeds)),
                  **{key: rows[0][key] for key in ("mode", "model_role", "checkpoint", "key_role", "key", "budget", "threshold")},
                  "detected_fraction_over_training_seeds": statistics.mean(r["detected"] for r in rows),
                  "uncertainty": "sample SD across training seeds; order permutations are not independent replicates"}
        for key in ("z", "clean_reference_nll", "actual_epsilon", "raw_tokens_collected", "truncation_rate", "repetition_rate"):
            values = [r[key] for r in rows if r[key] is not None]
            result[key + "_mean"] = statistics.mean(values) if values else None
            result[key + "_sd"] = statistics.stdev(values) if len(values) > 1 else None
        extra.append(result)
    return [{k: v for k, v in r.items() if not k.startswith("_")} for r in [*individuals, *reading.values(), *extra]]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("inputs", nargs="+", help="training directories and/or recipe JSON files")
    p.add_argument("--runs-root", default="runs", help="search here when aggregating a recipe")
    p.add_argument("--out", default="summary.csv")
    args = p.parse_args(argv)
    runs, records = set(), []
    for value in args.inputs:
        path = Path(value)
        if not path.exists():
            records.append({"record_type": "missing", "status": "missing_input", "run_dir": str(path)})
            continue
        if path.is_dir():
            runs.add(path.resolve())
            continue
        spec = json.loads(path.read_text())
        expected = expand_recipe(spec, base_dir=path.resolve().parent, ready=True)
        discovered = defaultdict(list)
        for candidate in Path(args.runs_root).rglob("config.json"):
            cfg = json.loads(candidate.read_text())
            if "n_examples" in cfg and cfg.get("training_hash"):
                discovered[cfg["training_hash"]].append(candidate.parent.resolve())
        for run in expected:
            if not discovered[run["training_hash"]]:
                records.append({"record_type": "missing", "status": "missing_training_run", "training_hash": run["training_hash"],
                                "run_id": run["run_id"], "label": run["label"]})
            runs.update(discovered[run["training_hash"]])
    for run in sorted(runs):
        try:
            records.extend(collect_run(run))
        except (OSError, ValueError, KeyError) as exc:
            records.append({"record_type": "failed", "status": "invalid_run", "run_dir": str(run), "error": str(exc)})
    rows = summarize(records)
    columns = ["record_type", "status", "mode", "checkpoint", "training_seed", "budget", "key_role", "z", "clean_reference_nll"]
    columns += sorted(set().union(*(r.keys() for r in rows)) - set(columns)) if rows else []
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    temp = out.with_name(out.name + ".tmp")
    with temp.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(out)
    print(f"{out}: {len(rows)} rows; capability evaluation remains unconfigured")
    return rows


if __name__ == "__main__":
    main()
