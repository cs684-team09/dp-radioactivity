"""Make the training, validation and evaluation files of the core study (4 teacher deltas x 4 training modes).

Each teacher dataset's train.jsonl holds the same 11,186 questions in the same order (teacher/filter.py), so:
  d<delta>/train_10k.jsonl  the first 10,000 lines of that delta's train.jsonl: the same 10,000 questions for every delta
  validation.jsonl          lines 10,001-11,000 of delta 0's train.jsonl: clean answers the students never train on
  eval_heldout.jsonl        the 1,000 held-out questions made by prep_eli5.py (never in the pool)
  splits_manifest.json      source commits, row ranges and SHA256 of every file above
The sources are the pinned commits below, checked against their md5, so every person gets identical files.
Without --source-dir they are downloaded from Hugging Face (needs `hf auth login`, run it on the Cook login node).
Nothing is uploaded unless --upload is given: then train_10k.jsonl is added to each delta's dataset repo (next to its
config.json, which training needs at the same commit) and validation.jsonl, eval_heldout.jsonl and the manifest go
to EVAL_REPO. It prints the new commit of each repo: put them into experiments/specs/core4.json.
"""
import argparse
import hashlib
import json
from pathlib import Path

from hf_data import check_disjoint

N_TRAIN, N_VALIDATION = 10_000, 1_000
EVAL_REPO = "cs684-team09/eli5-1.7b-eval"
EVAL_MD5 = "f2be1f3fe3edc2cb7fd659da22aa1883"  # eval_heldout.jsonl, see README
# delta -> (HF dataset repo, pinned commit, md5 of its train.jsonl: the 11,186 questions that passed in all four runs)
SOURCES = {
    0: ("cs684-team09/eli5-1.7b-kgw-delta0", "cc49744ea38d27346ae91a6d31b853b1de783141", "60e0e5c36dfc9e1735861fdb785a1449"),
    1: ("cs684-team09/eli5-1.7b-kgw-delta1", "459cea4ef94dac19f73e83be4abd6bc57b3961bd", "179e5a70d049944fd59d940e4f178183"),
    2: ("cs684-team09/eli5-1.7b-kgw-delta2", "6d4d9e090d664d8dd3a94898be9edc61ea7cadf3", "918a0e2cec4729657452f6d917326435"),
    4: ("cs684-team09/eli5-1.7b-kgw-delta4", "e123492768de85a64854f298638f62da54515352", "f5798e41d04119b34c6f43f801788494"),
}


def digest(data, algorithm):
    return hashlib.new(algorithm, data).hexdigest()


def read_source(delta, source_dir):
    """Raw bytes of one delta's train.jsonl (local folder or the pinned HF commit), checked against its md5."""
    repo, revision, md5 = SOURCES[delta]
    if source_dir:
        path = Path(source_dir) / f"eli5_1.7b_kgw_d{delta}_g25" / "train.jsonl"
    else:
        from huggingface_hub import hf_hub_download
        path = Path(hf_hub_download(repo, "train.jsonl", repo_type="dataset", revision=revision))
    data = path.read_bytes()
    if digest(data, "md5") != md5:
        raise SystemExit(f"{path}: md5 {digest(data, 'md5')} differs from the pinned {md5} (delta {delta}, {repo}@{revision[:8]})")
    return data


def build_splits(train_bytes, eval_bytes, n_train=N_TRAIN, n_validation=N_VALIDATION):
    """train_bytes: delta -> the raw train.jsonl. Returns {filename: bytes}; raises if the sets are not what they should be."""
    lines = {d: b.splitlines(keepends=True) for d, b in train_bytes.items()}
    rows = {d: [json.loads(line) for line in ls] for d, ls in lines.items()}
    ids = {d: [r["question_id"] for r in rs] for d, rs in rows.items()}
    if 0 not in ids or n_train <= 0 or n_validation <= 0:
        raise ValueError("clean delta 0 and positive training/validation sizes are required")
    first = min(ids)
    for d in ids:
        if len(set(ids[d])) != len(ids[d]):
            raise ValueError(f"duplicate question IDs in delta {d}")
        if ids[d] != ids[first]:
            raise SystemExit(f"delta {d} has different questions or a different order than delta {first}")
        if [r["question"] for r in rows[d]] != [r["question"] for r in rows[first]]:
            raise ValueError(f"question text differs for matching IDs in delta {d}")
    if len(ids[first]) < n_train + n_validation:
        raise SystemExit(f"only {len(ids[first])} shared questions, need {n_train} + {n_validation}")
    out = {f"d{d}/train_10k.jsonl": b"".join(ls[:n_train]) for d, ls in lines.items()}
    out["validation.jsonl"] = b"".join(lines[0][n_train:n_train + n_validation])
    out["eval_heldout.jsonl"] = eval_bytes
    check_disjoint({"training": rows[0][:n_train], "validation": rows[0][n_train:n_train + n_validation],
                    "evaluation": [json.loads(line) for line in eval_bytes.splitlines()]})
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default="data/splits", help="where to write the files")
    p.add_argument("--eval-heldout", default="data/eli5/eval_heldout.jsonl", help="made by prep_eli5.py")
    p.add_argument("--source-dir", help="folder holding runs/eli5_1.7b_kgw_d<delta>_g25/train.jsonl, instead of downloading")
    p.add_argument("--upload", action="store_true", help="publish the files (private repos) and print the new commits")
    args = p.parse_args()

    eval_bytes = Path(args.eval_heldout).read_bytes()
    if digest(eval_bytes, "md5") != EVAL_MD5:
        raise SystemExit(f"{args.eval_heldout} is not the held-out file from prep_eli5.py (md5 differs from the README)")
    files = build_splits({d: read_source(d, args.source_dir) for d in SOURCES}, eval_bytes)
    manifest = {"n_train": N_TRAIN, "n_validation": N_VALIDATION,
                "sources": {str(d): {"repo": r, "revision": v, "train_jsonl_md5": m} for d, (r, v, m) in SOURCES.items()},
                "note": "train_10k = lines 1-10,000 of train.jsonl; validation = delta 0 lines 10,001-11,000",
                "sha256": {name: digest(b, "sha256") for name, b in sorted(files.items())}}
    files["splits_manifest.json"] = (json.dumps(manifest, indent=2) + "\n").encode()
    out = Path(args.out)
    for name, data in files.items():
        (out / name).parent.mkdir(parents=True, exist_ok=True)
        (out / name).write_bytes(data)
    print(f"wrote {len(files)} files to {out}: " + ", ".join(sorted(files)))
    if not args.upload:
        return

    from huggingface_hub import CommitOperationAdd, HfApi
    api = HfApi()
    print(f"logged in as {api.whoami()['name']}")
    refs = {}
    for delta, (repo, _, _) in SOURCES.items():
        commit = api.create_commit(repo, repo_type="dataset", commit_message="Add train_10k.jsonl (first 10,000 questions)",
                                   operations=[CommitOperationAdd("train_10k.jsonl", files[f"d{delta}/train_10k.jsonl"])])
        refs[f"delta{delta}"] = {"repo_id": repo, "revision": commit.oid, "filename": "train_10k.jsonl"}
    api.create_repo(EVAL_REPO, repo_type="dataset", private=True, exist_ok=True)
    commit = api.create_commit(EVAL_REPO, repo_type="dataset", commit_message="Validation and held-out evaluation questions",
                               operations=[CommitOperationAdd(n, files[n]) for n in
                                           ("validation.jsonl", "eval_heldout.jsonl", "splits_manifest.json")])
    refs["validation"] = {"repo_id": EVAL_REPO, "revision": commit.oid, "filename": "validation.jsonl"}
    refs["evaluation"] = {"repo_id": EVAL_REPO, "revision": commit.oid, "filename": "eval_heldout.jsonl"}
    print("uploaded. Pin these in experiments/specs/core4.json:")
    print(json.dumps(refs, indent=2))


if __name__ == "__main__":
    main()
