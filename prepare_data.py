"""Download-only login-node setup and offline, allocated paired-teacher preparation.

Use experiments.py load/expand/submit. This script is the worker's first child
stage; --local is only for explicit local fixtures. No model weights are loaded.
"""
import argparse
import copy
import json
import os
import random
import re
import shutil
import tempfile
from pathlib import Path

import config
from hf_data import (ANSWER_FIELDS, check_disjoint, file_metadata, load_jsonl, question_key,
                     reference, resolve_file, sibling, tokenizer_fingerprint, validate_reference)
from watermarks import from_run_config, validate_watermark

KIND = "paired_teacher_v1"
FILES = {"clean/train.jsonl", "clean/config.json", "watermarked/train.jsonl", "watermarked/config.json",
         "validation.jsonl", "evaluation.jsonl", "data_manifest.json"}


def mixture_folder(fraction):
    return f"mixtures/wm-{fraction * 100:g}pct"


def output_files(description):
    return FILES | {f"{mixture_folder(fraction)}/{name}"
                    for fraction in description.get("mixture_fractions", [])
                    for name in ("train.jsonl", "config.json", "mixture_manifest.json", "DONE")}


def describe(spec, base_dir, ready=False):
    """Small metadata only: declaring future outputs must never scan a corpus."""
    from experiments import fields, number
    prep = spec.get("preparation")
    if prep is None:
        return None
    fields(prep, {"kind", "sources", "output_dir", "train_size", "validation_size", "evaluation_size", "seed",
                  "teacher_revision_status", "selection", "filters", "watermarks", "mixture_fractions"}, "preparation",
           ("kind", "sources", "output_dir", "train_size", "validation_size", "evaluation_size", "seed"))
    if prep["kind"] != KIND:
        raise ValueError(f"unknown preparation kind {prep['kind']!r}")
    fields(prep["sources"], {"clean", "watermarked"}, "paired sources", ("clean", "watermarked"))
    sources = {}
    base = Path(base_dir).resolve()
    for name, source in prep["sources"].items():
        fields(source, {"data", "config", "config_sha256"}, "source", ("data", "config", "config_sha256"))
        item = {}
        for key in ("data", "config"):
            ref = validate_reference(source[key], allow_placeholders=not ready)
            if "path" in ref:
                ref["path"] = str((base / Path(ref["path"]).expanduser()).resolve())
            item[key] = ref
        if ("repo_id" in item["data"] and (item["data"]["repo_id"], item["data"]["revision"]) !=
                (item["config"].get("repo_id"), item["config"].get("revision"))):
            raise ValueError("raw data and metadata must have the same pinned dataset revision")
        if not isinstance(source["config_sha256"], str) or not re.fullmatch(r"[0-9a-f]{64}", source["config_sha256"]):
            raise ValueError("source config needs a SHA256 digest")
        sources[name] = {**item, "config_sha256": source["config_sha256"]}
    for key in ("train_size", "validation_size", "evaluation_size", "seed"):
        number(prep[key], key, integer=True, strict=key != "seed")
    if not isinstance(prep["output_dir"], str) or not prep["output_dir"]:
        raise ValueError("preparation output_dir must be a directory path")
    output = (base / Path(prep["output_dir"]).expanduser()).resolve()
    defaults = spec.get("training_defaults", {})
    maximum = defaults.get("max_len", config.MAX_SEQ_LEN)
    number(maximum, "max_len", integer=True, strict=True)
    watermarks = {}
    if "watermarks" in prep:
        fields(prep["watermarks"], set(sources), "preparation watermarks", set(sources))
        watermarks = {name: validate_watermark(wm) for name, wm in prep["watermarks"].items()}
    fractions = prep.get("mixture_fractions", [])
    if not isinstance(fractions, list):
        raise ValueError("mixture_fractions must be a list")
    for fraction in fractions:
        number(fraction, "mixture fraction", maximum=1)
    if len(set(fractions)) != len(fractions):
        raise ValueError("duplicate mixture fractions")
    fractions = sorted(float(f) for f in fractions)
    if len({mixture_folder(f) for f in fractions}) != len(fractions):
        raise ValueError("mixture fractions produce conflicting directory names")
    seen = set()
    for dataset in spec["datasets"]:
        path = (base / Path(dataset["data"].get("path", ""))).resolve()
        matches = [name for name in sources if path == output / name / "train.jsonl"]
        wm = validate_watermark(dataset["watermark"])
        if not matches and dataset.get("fraction") in fractions:
            fraction = dataset["fraction"]
            if path == output / mixture_folder(fraction) / "train.jsonl":
                if wm != watermarks.get("watermarked"):
                    raise ValueError("mixture detector watermark must match the declared watermarked source")
                matches = [mixture_folder(fraction)]
        if len(matches) != 1 or path in seen:
            raise ValueError("prepared datasets must reference unique declared clean/watermarked or mixture outputs")
        seen.add(path)
        name = matches[0]
        if name in sources:
            if name in watermarks and watermarks[name] != wm:
                raise ValueError("dataset watermark differs from the declared preparation source")
            watermarks[name] = wm
    if set(watermarks) != set(sources):
        raise ValueError("preparation requires both clean and watermarked datasets")
    selection = prep.get("selection", "random")
    if selection not in {"random", "shortest"}:
        raise ValueError("preparation selection must be random or shortest")
    defaults = {"min_answer_tokens": config.MIN_ANSWER_TOKENS, "max_answer_tokens": config.MAX_ANSWER_TOKENS,
                "require_eos": True, "repetition": True, "list_formatting": True}
    fields(prep.get("filters", {}), defaults, "preparation filters")
    filters = {**defaults, **prep.get("filters", {})}
    for key in ("min_answer_tokens", "max_answer_tokens"):
        number(filters[key], key, integer=True)
    if filters["max_answer_tokens"] < filters["min_answer_tokens"]:
        raise ValueError("maximum answer length is less than minimum answer length")
    for key in ("require_eos", "repetition", "list_formatting"):
        if type(filters[key]) is not bool:
            raise ValueError(f"{key} must be boolean")
    for ref, expected in ((spec.get("validation", {}), output / "validation.jsonl"),
                          (spec["generation"]["prompts"], output / "evaluation.jsonl")):
        if set(ref) != {"path"} or (base / Path(ref["path"])).resolve() != expected:
            raise ValueError("prepared validation/evaluation must reference the declared preparation outputs")
    result = {**copy.deepcopy(prep), "sources": sources, "output_dir": str(output),
            "student": spec["student"], "teacher": spec["teacher"], "max_len": maximum,
            "watermarks": watermarks, "system_prompt": config.SYSTEM_PROMPT,
            "selection": selection, "filters": filters}
    if fractions:
        result["mixture_fractions"] = fractions
    return result


def deferred_paths(description):
    root = Path(description["output_dir"])
    return {str(root / name) for name in output_files(description) if name.endswith(".jsonl")}


def source_refs(spec, base_dir):
    prep = describe(spec, base_dir, ready=True)
    if prep:
        return [ref for source in prep["sources"].values() for key, ref in source.items() if key in {"data", "config"}]
    refs = []
    for data in spec["datasets"]:
        ref = reference(data["data"])
        refs.extend([ref, sibling(ref, "config.json")])
    if spec.get("validation"):
        refs.append(reference(spec["validation"]))
    refs.append(reference(spec["generation"]["prompts"]))
    for ref in refs:
        if "path" in ref:
            ref["path"] = str((Path(base_dir) / Path(ref["path"]).expanduser()).resolve())
    return refs


def download(spec, base_dir):
    """Network/file downloads and metadata only. No JSONL parsing, filtering, or tokenization."""
    from huggingface_hub import hf_hub_download, snapshot_download
    for model in (spec["student"], spec["teacher"]):
        validate_reference({**model, "filename": "config.json"})
    for ref in source_refs(spec, base_dir):
        if "path" in ref:
            if not Path(ref["path"]).is_file():
                raise ValueError(f"local source is missing: {ref['path']}")
        else:
            hf_hub_download(repo_id=ref["repo_id"], repo_type="dataset", revision=ref["revision"], filename=ref["filename"])
    seen = set()
    for model in (spec["student"], spec["teacher"]):
        identity = (model["repo_id"], model["revision"])
        if identity not in seen:
            snapshot_download(model["repo_id"], revision=model["revision"], ignore_patterns=["onnx/*"])
            seen.add(identity)


def apply_overrides(spec, values):
    """Generic --set path=value overrides, applied before validation and pinning."""
    result = copy.deepcopy(spec)
    for expression in values:
        if "=" not in expression:
            raise ValueError("--set expects dotted.path=value")
        key, value = expression.split("=", 1)
        parts = key.split(".")
        if any(not part for part in parts):
            raise ValueError("override paths cannot be empty")
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            pass  # Bare strings such as main or random are convenient CLI values.
        parent = result
        for part in parts[:-1]:
            if part not in parent:
                parent[part] = {}
            parent = parent[part]
            if not isinstance(parent, dict):
                raise ValueError("override paths traverse JSON objects; replace a whole list to change list entries")
        parent[parts[-1]] = value
    return result


def relocate(spec, source_base, destination_base):
    """Local inputs resolve beside their source; generated outputs beside the resolved recipe."""
    spec = copy.deepcopy(spec)
    source_base, destination_base = Path(source_base).resolve(), Path(destination_base).resolve()
    original_output = None
    new_output = None
    if spec.get("preparation"):
        path = Path(spec["preparation"]["output_dir"]).expanduser()
        original_output = (source_base / path).resolve()
        new_output = (destination_base / path).resolve()
        spec["preparation"]["output_dir"] = str(new_output)
    def local(ref, generated=False):
        if "path" in ref:
            path = (source_base / Path(ref["path"]).expanduser()).resolve()
            if generated and original_output is not None and path.is_relative_to(original_output):
                path = new_output / path.relative_to(original_output)
            ref["path"] = str(path)
    for dataset in spec["datasets"]:
        local(dataset["data"], generated=True)
    if spec.get("validation"):
        local(spec["validation"], generated=True)
    local(spec["generation"]["prompts"], generated=True)
    if spec.get("preparation"):
        for source in spec["preparation"]["sources"].values():
            for key in ("data", "config"):
                local(source[key])
    return spec


def resolve_recipe(spec):
    """Resolve only requested HF revisions and small source metadata; never inspect JSONL."""
    from huggingface_hub import HfApi, hf_hub_download
    api = HfApi()
    revisions = {}
    def pin(repo, revision, repo_type):
        if not isinstance(revision, str) or not revision or revision.startswith("REPLACE_"):
            raise ValueError("choose an exact SHA or explicit branch/tag (e.g. main) before loading")
        if re.fullmatch(r"[0-9a-fA-F]{40}", revision):
            return revision.lower()
        key = (repo_type, repo, revision)
        if key not in revisions:
            info = api.repo_info(repo, repo_type=repo_type, revision=revision)
            revisions[key] = info.sha
        return revisions[key]
    def pin_ref(ref):
        if "repo_id" in ref:
            ref["revision"] = pin(ref["repo_id"], ref["revision"], "dataset")
        return validate_reference(ref)
    def metadata(ref):
        if "path" in ref:
            path = Path(ref["path"])
        else:
            path = Path(hf_hub_download(repo_id=ref["repo_id"], repo_type="dataset",
                                       revision=ref["revision"], filename=ref["filename"]))
        return json.loads(path.read_text()), file_metadata(ref, path)["sha256"]
    configs = []
    prep = spec.get("preparation")
    if prep:
        for source in prep["sources"].values():
            source["data"] = pin_ref(source["data"])
            source["config"] = pin_ref(source["config"])
            cfg, digest = metadata(source["config"])
            if source.get("config_sha256") not in (None, digest):
                raise ValueError("source metadata differs from its declared digest")
            source["config_sha256"] = digest
            configs.append(cfg)
    else:
        for dataset in spec["datasets"]:
            dataset["data"] = pin_ref(dataset["data"])
        if spec.get("validation"):
            spec["validation"] = pin_ref(spec["validation"])
        spec["generation"]["prompts"] = pin_ref(spec["generation"]["prompts"])
    for role in ("student", "teacher"):
        model = spec[role]
        if model["revision"] == "source":
            if role != "teacher":
                raise ValueError("source revision is supported only for the teacher model")
            if not configs:
                configs = [metadata(sibling(d["data"], "config.json"))[0] for d in spec["datasets"]]
            recorded = {cfg.get("model_revision") for cfg in configs}
            if None in recorded or "" in recorded:
                raise ValueError("source teacher revision is unrecorded; choose an explicit teacher revision with --set teacher.revision=...")
            shas = {pin(model["repo_id"], r, "model") for r in recorded}
            if len(shas) != 1:
                raise ValueError("source datasets record different teacher model revisions")
            model["revision"] = shas.pop()
        else:
            model["revision"] = pin(model["repo_id"], model["revision"], "model")
    if prep:
        if any(cfg["model"] != spec["teacher"]["repo_id"] for cfg in configs):
            raise ValueError("source teacher model differs from the recipe")
        prep["teacher_revision_status"] = (
            "original generation revision partly/unrecorded; recipe pin is for tokenizer checks"
            if any(not c.get("model_revision") for c in configs) else
            "source generation revisions retained in source metadata; recipe declares the tokenizer/model pin")
    return spec


def load_recipe(filename, out=None, overrides=()):
    """Load any recipe; --out writes an immutable pinned copy after generic CLI overrides."""
    from experiments import canonical_hash, expand_recipe
    from pipeline import atomic_json, locked
    source = Path(filename).resolve()
    request = apply_overrides(json.loads(source.read_text()), overrides)
    if out is None:
        if overrides:
            raise ValueError("--set requires --out so resolved command-line settings are saved")
        expand_recipe(request, base_dir=source.parent, ready=True)
        download(request, source.parent)
        print(f"Downloaded exact recipe inputs: {source}")
        return request
    target = Path(out).resolve()
    if target == source:
        raise ValueError("--out must differ from the source recipe; templates are never overwritten")
    request = relocate(request, source.parent, target.parent)
    identity = canonical_hash(request)
    receipt = target.with_name(target.name + ".load.json")
    with locked(target.with_name("." + target.name + ".lock")):
        if receipt.exists():
            record = json.loads(receipt.read_text())
            if record["request_hash"] != identity:
                raise ValueError("existing resolved recipe has different settings; choose a new --out directory")
            spec = record["resolved"]
            if canonical_hash(spec) != record["resolved_hash"]:
                raise ValueError("resolved input receipt is corrupt")
        else:
            if target.exists():
                raise ValueError("output already exists without a load receipt; choose a new --out directory")
            spec = resolve_recipe(copy.deepcopy(request))
            expand_recipe(spec, base_dir=target.parent, ready=True)
            atomic_json(receipt, {"source": str(source), "request_hash": identity,
                                 "resolved_hash": canonical_hash(spec), "resolved": spec})
        if target.exists():
            if json.loads(target.read_text()) != spec:
                raise ValueError("resolved recipe was modified; refusing to overwrite it")
        else:
            atomic_json(target, spec)
        download(spec, target.parent)  # Retries reuse pinned revisions after interrupted downloads.
    print(f"Downloaded pinned inputs. Resolved recipe: {target}")
    print("No answer records parsed and no tokenizer/model loaded. Declared preparation runs in the compute worker.")
    if spec.get("preparation"):
        print(f"Teacher provenance: {spec['preparation'].get('teacher_revision_status', 'declared in source metadata')}")
    return spec


def verify_prepared(description):
    from experiments import canonical_hash
    root = Path(description["output_dir"])
    if not root.exists():
        return False
    marker = root / "PREPARED.json"
    if not marker.is_file():
        raise ValueError(f"preparation output exists without completion metadata: {root}")
    meta = json.loads(marker.read_text())
    if meta["preparation_hash"] != canonical_hash(description) or set(meta["files"]) != output_files(description):
        raise ValueError("prepared inputs belong to a different preparation configuration")
    for name, expected in meta["files"].items():
        path = root / name
        if not path.resolve().is_relative_to(root.resolve()) or file_metadata({"path": str(path)}, path)["sha256"] != expected:
            raise ValueError(f"prepared input is corrupt: {path}")
    return True


def prepare(description, *, persistent=False):
    """Offline corpus parsing/filtering/tokenization, only called by an allocated child."""
    from experiments import canonical_hash
    from pipeline import atomic_json, locked
    from teacher.filter import too_repetitive, has_list_formatting
    from transformers import AutoTokenizer
    if description.get("kind") != KIND or description.get("system_prompt") != config.SYSTEM_PROMPT:
        raise ValueError("unknown preparation kind or changed system prompt")
    root = Path(description["output_dir"])
    if persistent and not root.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("prepared inputs must live in persistent home storage")
    with locked(root.parent / ("." + root.name + ".lock")):
        if verify_prepared(description):
            return root
        rows, configs, sources = {}, {}, {}
        for name, source in description["sources"].items():
            path = resolve_file(source["config"], offline=True)
            if persistent and any(not p.resolve().is_relative_to(Path.home().resolve())
                                  for p in (path, resolve_file(source["data"], offline=True))):
                raise ValueError("raw input caches must live in persistent home storage")
            meta = file_metadata(source["config"], path)
            if meta["sha256"] != source["config_sha256"]:
                raise ValueError("cached source metadata differs from the download manifest")
            cfg = configs[name] = json.loads(path.read_text())
            if (cfg["model"] != description["teacher"]["repo_id"] or from_run_config(cfg) != description["watermarks"][name]
                    or cfg.get("system_prompt", config.SYSTEM_PROMPT) != description["system_prompt"]):
                raise ValueError("source teacher/watermark/prompt metadata differs from preparation manifest")
            records, data_source = load_jsonl(source["data"], ANSWER_FIELDS, offline=True)
            rows[name] = {r["question_id"]: r for r in records}
            sources[name] = {"data": data_source, "config": meta, "available_answers": len(records)}
        tok = AutoTokenizer.from_pretrained(description["student"]["repo_id"], revision=description["student"]["revision"],
                                           local_files_only=True)
        teacher = AutoTokenizer.from_pretrained(description["teacher"]["repo_id"], revision=description["teacher"]["revision"],
                                               local_files_only=True)
        config.check_tokenizers(teacher, tok)
        fingerprint = tokenizer_fingerprint(tok)
        if any(c.get("tokenizer_fingerprint") not in (None, fingerprint) for c in configs.values()):
            raise ValueError("source tokenizer fingerprint differs from cached tokenizers")
        if configs["clean"]["vocab_size"] != configs["watermarked"]["vocab_size"]:
            raise ValueError("source vocabulary sizes differ")
        candidates, seen = [], set()
        for qid, clean in rows["clean"].items():
            marked = rows["watermarked"].get(qid)
            if marked is None:
                continue
            if clean["question"] != marked["question"]:
                raise ValueError(f"paired question text differs for {qid!r}")
            pair = (clean, marked)
            filters = description["filters"]
            if any(not r["token_ids"] or not filters["min_answer_tokens"] <= len(r["token_ids"]) <= filters["max_answer_tokens"]
                   or filters["require_eos"] and not r["finished_with_eos"]
                   or filters["repetition"] and too_repetitive(r["answer"])
                   or filters["list_formatting"] and has_list_formatting(r["answer"]) for r in pair):
                continue
            prompt_len = len(tok(config.render(tok, clean["question"]), add_special_tokens=False).input_ids)
            if any(prompt_len + len(r["token_ids"]) + int(r["finished_with_eos"]) > description["max_len"] for r in pair):
                continue
            normalized = question_key(clean["question"])
            if normalized in seen:
                continue
            seen.add(normalized)
            candidates.append((max(len(r["token_ids"]) for r in pair), str(qid), qid))
        count = sum(description[k] for k in ("train_size", "validation_size", "evaluation_size"))
        if len(candidates) < count:
            raise ValueError(f"need {count} eligible complete paired answers, found {len(candidates)}; prepare a new recipe with suitable sizes/max_len")
        rng = random.Random(description["seed"])
        if description["selection"] == "shortest":
            candidates.sort()
            selected = [v[2] for v in candidates[:count]]
            rng.shuffle(selected)
        else:
            selected = sorted((v[2] for v in candidates), key=lambda q: (type(q).__name__, str(q)))
            rng.shuffle(selected)
            selected = selected[:count]
        nv, ne = description["validation_size"], description["evaluation_size"]
        val_ids, eval_ids, train_ids = selected[:nv], selected[nv:nv+ne], selected[nv+ne:]
        validation = [rows["clean"][qid] for qid in val_ids]
        evaluation = [{"question_id": qid, "question": rows["clean"][qid]["question"]} for qid in eval_ids]
        clean_train = [rows["clean"][qid] for qid in train_ids]
        marked_train = [rows["watermarked"][qid] for qid in train_ids]
        check_disjoint({"training": clean_train, "validation": validation, "evaluation": evaluation})
        valid_ids = set(tok.get_vocab().values())
        if any(t not in valid_ids for r in clean_train + marked_train + validation for t in r["token_ids"]):
            raise ValueError("source answer IDs are outside the shared tokenizer vocabulary")
        root.parent.mkdir(parents=True, exist_ok=True)
        temp = Path(tempfile.mkdtemp(prefix="." + root.name + "-", dir=root.parent))
        try:
            def write_rows(name, values):
                path = temp / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("".join(json.dumps(r) + "\n" for r in values))
            write_rows("validation.jsonl", validation)
            write_rows("evaluation.jsonl", evaluation)
            for name, values in (("clean", clean_train), ("watermarked", marked_train)):
                write_rows(name + "/train.jsonl", values)
                atomic_json(temp / name / "config.json", {**configs[name], "prepared_source": sources[name],
                            "preparation_hash": canonical_hash(description), "tokenizer_fingerprint": tokenizer_fingerprint(tok)})
            if description.get("mixture_fractions"):
                from mix_data import build_mixtures, write_mixture
                clean_wm, marked_wm = description["watermarks"]["clean"], description["watermarks"]["watermarked"]
                if (clean_wm["algorithm"] != "kgw" or marked_wm["algorithm"] != "kgw"
                        or clean_wm["parameters"]["delta"] != 0 or marked_wm["parameters"]["delta"] <= 0):
                    raise ValueError("mixture preparation currently requires clean and positive-strength KGW sources")
                mixed = build_mixtures(clean_train, marked_train, size=len(train_ids),
                                       fractions=description["mixture_fractions"], seed=description["seed"],
                                       excluded={"validation": validation, "evaluation": evaluation})
                exclusions = {"validation": canonical_hash(validation), "evaluation": canonical_hash(evaluation)}
                for fraction, (values, stats) in mixed.items():
                    stats.update(sources=sources, exclusions=exclusions,
                                 preparation_hash=canonical_hash(description), tokenizer_fingerprint=fingerprint)
                    write_mixture(temp / mixture_folder(fraction), values, stats,
                                  {**configs["watermarked"], "preparation_hash": canonical_hash(description),
                                   "tokenizer_fingerprint": fingerprint})
            atomic_json(temp / "data_manifest.json", {"description": description, "sources": sources,
                        "eligible_pairs": len(candidates), "training_ids": train_ids, "validation_ids": val_ids,
                        "evaluation_ids": eval_ids, "tokenizer_fingerprint": tokenizer_fingerprint(tok),
                        "selection_bias": "length-based selection" if description["selection"] == "shortest" else None,
                        "capability_evaluator": "unconfigured"})
            hashes = {name: file_metadata({"path": str(temp / name)}, temp / name)["sha256"]
                      for name in sorted(output_files(description))}
            atomic_json(temp / "PREPARED.json", {"preparation_hash": canonical_hash(description), "files": hashes})
            os.rename(temp, root)
        finally:
            if temp.exists():
                shutil.rmtree(temp)
        print(f"Prepared {len(train_ids)} training / {nv} validation / {ne} evaluation questions: {root}", flush=True)
    return root


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", required=True)
    p.add_argument("--local", action="store_true", help="explicit local fixture execution")
    args = p.parse_args(argv)
    if not args.local and not os.environ.get("SLURM_JOB_ID"):
        p.error("data preparation requires a compute allocation; use experiments.py load on the login node")
    prepare(json.loads(Path(args.manifest).read_text()), persistent=not args.local)


if __name__ == "__main__":
    main()
