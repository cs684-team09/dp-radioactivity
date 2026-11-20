"""Pinned Hugging Face JSONL files and local development inputs.

References are {repo_id, revision, filename} or {path}. CLI arguments may name
a JSON reference file, a local JSONL file/directory, or a repo plus --*-revision.
"""
import hashlib
import json
import os
import re
from pathlib import Path, PurePosixPath

import config


COMMIT = re.compile(r"[0-9a-fA-F]{40}\Z")
QUESTION_FIELDS = ("question_id", "question")
ANSWER_FIELDS = QUESTION_FIELDS + ("answer", "token_ids", "finished_with_eos", "num_answer_tokens")


def exact_revision(value, label="revision"):
    if not isinstance(value, str) or not COMMIT.fullmatch(value):
        raise ValueError(f"{label} must be a full 40-character HF commit SHA, not a branch, tag, or placeholder")
    return value.lower()


def validate_reference(ref, *, allow_placeholders=False):
    if not isinstance(ref, dict):
        raise ValueError("data reference must be an object with path or repo_id/revision/filename")
    if "path" in ref:
        if set(ref) != {"path"} or not isinstance(ref["path"], str) or not ref["path"]:
            raise ValueError("local reference must contain only a nonempty path")
        return dict(ref)
    if set(ref) != {"repo_id", "revision", "filename"}:
        raise ValueError("HF reference requires exactly repo_id, revision, filename")
    if not isinstance(ref["repo_id"], str) or not re.fullmatch(r"[\w.-]+/[\w.-]+", ref["repo_id"]):
        raise ValueError("repo_id must be namespace/repository")
    name = ref["filename"]
    if (not isinstance(name, str) or not name or "\\" in name
            or PurePosixPath(name).is_absolute() or ".." in PurePosixPath(name).parts):
        raise ValueError("filename must be a relative repository filename without '..'")
    revision = ref["revision"]
    if allow_placeholders and isinstance(revision, str) and revision.startswith("REPLACE_"):
        return dict(ref)
    return {**ref, "revision": exact_revision(revision)}


def reference(source, filename=None, revision=None):
    """Normalize CLI input; relative paths inside reference JSON resolve beside it."""
    if isinstance(source, dict):
        ref = validate_reference(source)
    else:
        path = Path(source).expanduser()
        if path.is_file() and path.suffix == ".json":
            ref = validate_reference(json.loads(path.read_text()))
            if "path" in ref and not Path(ref["path"]).is_absolute():
                ref["path"] = str(path.resolve().parent / ref["path"])
        elif path.exists() or str(source).startswith(("/", "./", "../", "~")) or str(source).endswith(".jsonl"):
            ref = {"path": str(path / filename if path.is_dir() and filename else path)}
        else:
            if filename is None:
                raise ValueError("HF input requires a reference JSON file or a filename")
            ref = validate_reference({"repo_id": str(source), "revision": revision, "filename": filename})
    if revision is not None:
        if "path" in ref or exact_revision(revision) != ref["revision"]:
            raise ValueError("revision flag conflicts with the input reference")
    return ref


def sibling(ref, filename):
    """Another file in the same pinned repository (or local file's directory)."""
    ref = validate_reference(ref)
    if "path" in ref:
        return {"path": str(Path(ref["path"]).parent / filename)}
    return validate_reference({**ref, "filename": str(PurePosixPath(ref["filename"]).parent / filename)})


def resolve_file(ref, *, offline=None):
    ref = validate_reference(ref)
    if "path" in ref:
        path = Path(ref["path"]).expanduser()
    else:
        from huggingface_hub import hf_hub_download
        from huggingface_hub.utils import HfHubHTTPError, LocalEntryNotFoundError
        if offline is None:
            offline = os.environ.get("HF_HUB_OFFLINE", "").upper() in {"1", "TRUE", "YES", "ON"}
        try:
            path = Path(hf_hub_download(repo_id=ref["repo_id"], revision=ref["revision"],
                                        filename=ref["filename"], repo_type="dataset",
                                        local_files_only=offline))
        except (OSError, ValueError, HfHubHTTPError, LocalEntryNotFoundError) as exc:
            raise ValueError(f"cannot load {ref['repo_id']}@{ref['revision']}/{ref['filename']}; "
                             "cache this exact revision on the login node and check HF access") from exc
    if not path.is_file():
        raise ValueError(f"input file not found: {path}")
    return path


def file_metadata(ref, path):
    """Content digest also protects local inputs from silently changing on resume."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return {"reference": ref, "sha256": digest.hexdigest()}


def read_jsonl(path, required=QUESTION_FIELDS):
    rows, seen = [], set()
    with Path(path).open() as f:
        for line_number, line in enumerate(f, 1):
            if not line.strip():
                continue
            where = f"{path}:{line_number}"
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{where}: invalid JSON: {exc.msg}") from exc
            if not isinstance(row, dict) or any(k not in row for k in required):
                raise ValueError(f"{where}: required columns: {', '.join(required)}")
            qid = row.get("question_id")
            if type(qid) not in (int, str) or isinstance(qid, str) and not qid:
                raise ValueError(f"{where}: question_id must be an integer or nonempty string")
            if qid in seen:
                raise ValueError(f"{where}: duplicate question_id {qid!r}")
            seen.add(qid)
            if not isinstance(row.get("question"), str) or not row["question"].strip():
                raise ValueError(f"{where}: question must be nonempty text")
            if "token_ids" in required:
                ids = row["token_ids"]
                if (not isinstance(ids, list) or any(type(t) is not int or t < 0 for t in ids)
                        or type(row["finished_with_eos"]) is not bool
                        or type(row["num_answer_tokens"]) is not int
                        or row["num_answer_tokens"] != len(ids) or not isinstance(row["answer"], str)):
                    raise ValueError(f"{where}: invalid answer fields or token count")
            rows.append(row)
    if not rows:
        raise ValueError(f"{path}: no examples")
    return rows


def load_jsonl(ref, required=QUESTION_FIELDS, *, offline=None):
    path = resolve_file(ref, offline=offline)
    return read_jsonl(path, required), file_metadata(ref, path)


def question_key(text):
    return " ".join(re.sub(r"[^\w\s]", " ", text.lower()).split())


def check_disjoint(splits):
    """Catch both ID overlap and identical questions with different IDs."""
    ids, questions = {}, {}
    for label, rows in splits.items():
        for row in rows:
            qid, question = row["question_id"], question_key(row["question"])
            if qid in ids and ids[qid] != label:
                raise ValueError(f"question_id {qid!r} overlaps {ids[qid]} and {label}")
            if question in questions and questions[question] != label:
                raise ValueError(f"question text overlaps {questions[question]} and {label}: {row['question']!r}")
            ids[qid], questions[question] = label, label


def tokenizer_fingerprint(tok):
    value = {"vocab": tok.get_vocab(), "rendered_prompt": config.render(tok, "Why is the sky blue?")}
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=True).encode()).hexdigest()


def verify_adapter(path):
    """Validate immutable Phase 2 adapters without loading weights or importing torch."""
    path = Path(path)
    names = {"adapter_config.json", "adapter_model.safetensors", "adapter_model.bin"}
    if not (path / "adapter_config.json").is_file() or not any((path / n).is_file() for n in names - {"adapter_config.json"}):
        raise ValueError(f"incomplete adapter: {path}")
    metadata = None
    if (path / "metadata.json").exists():
        metadata = json.loads((path / "metadata.json").read_text())
        if any((path / n).is_file() and n not in metadata["files"] for n in names):
            raise ValueError(f"adapter metadata does not describe all weights/config: {path}")
        for name, expected in metadata["files"].items():
            file = path / name
            if file.resolve().parent != path.resolve() or not file.is_file():
                raise ValueError(f"invalid snapshot file: {name}")
            if file_metadata({"path": str(file)}, file)["sha256"] != expected:
                raise ValueError(f"snapshot file is corrupt: {file}")
    hashes = {name: file_metadata({"path": str(path / name)}, path / name)["sha256"]
              for name in sorted(names) if (path / name).is_file()}
    return metadata, hashes


def complete_generations(directory):
    """Read a sealed generation artifact. No partial lines or duplicate answers."""
    directory = Path(directory)
    path = directory / "generations.jsonl"
    cfg = json.loads((directory / "config.json").read_text())
    done = json.loads((directory / "DONE").read_text())
    rows = read_jsonl(path, ANSWER_FIELDS)
    from experiments import canonical_hash
    if (canonical_hash(cfg["generation_input"]) != cfg["generation_hash"] or len(rows) != cfg["n_prompts"]
            or cfg["generation_input"]["checkpoint_hash"] != cfg["target"]["checkpoint_hash"]):
        raise ValueError("generation configuration identity/count is inconsistent")
    if not path.read_bytes().endswith(b"\n"):
        raise ValueError(f"generation file has an incomplete final line: {path}")
    if (done["generation_hash"] != cfg["generation_hash"] or done["n_answers"] != len(rows)
            or done["sha256"] != file_metadata({"path": str(path)}, path)["sha256"]):
        raise ValueError(f"generation completion record differs from contents: {directory}")
    if any(r.get("generation_hash") != cfg["generation_hash"] for r in rows):
        raise ValueError("generation row identity differs from config")
    indices = [r.get("prompt_index") for r in rows]
    if (any(type(i) is not int for i in indices) or sorted(indices) != list(range(len(rows)))
            or any(r.get("checkpoint_hash") != cfg["target"]["checkpoint_hash"] for r in rows)):
        raise ValueError("generation checkpoint/order differs from config")
    return cfg, rows


def teacher_detection_result(run, cfg):
    """Optional for older runs; validate provenance before publication/aggregation."""
    path = Path(run) / "teacher_detection.json"
    if not path.exists():
        return None
    from experiments import canonical_hash
    from watermarks import from_run_config
    report = json.loads(path.read_text())
    identity = report["analysis_input"]
    if (report.get("status") != "complete" or report.get("data_role") != "teacher_training_answers"
            or report.get("analysis_hash") != canonical_hash(identity)
            or identity["training_source"]["sha256"] != cfg["sources"]["training"]["sha256"]
            or identity["teacher_config_source"]["sha256"] != cfg["sources"]["teacher"]["sha256"]
            or identity["watermark"] != from_run_config(cfg["teacher"])
            or report["evidence"]["watermark"] != identity["watermark"]):
        raise ValueError("teacher detection report differs from the actual training sources/settings")
    return report
