"""Incremental private experiment publication and explicit HF collection/aggregation."""
import hashlib
import json
import time
from pathlib import Path

from experiments import canonical_hash
from pipeline import atomic_json, read_json


def sha(value):
    if isinstance(value, bytes):
        return hashlib.sha256(value).hexdigest()
    h = hashlib.sha256()
    with Path(value).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def commit_files(api, repo, files, message, *, attempts=5):
    """Optimistic commits preserve concurrent teammates' disjoint paths."""
    from huggingface_hub import CommitOperationAdd
    from huggingface_hub.errors import HfHubHTTPError
    for attempt in range(attempts):
        info = api.repo_info(repo, repo_type='model')
        if not info.private:
            raise ValueError('experiment results must use a private HF model repo')
        try:
            return api.create_commit(repo, repo_type='model', parent_commit=info.sha,
                                     commit_message=message,
                                     operations=[CommitOperationAdd(k, v) for k, v in sorted(files.items())])
        except HfHubHTTPError as exc:
            if getattr(exc.response, 'status_code', None) not in (409, 412) or attempt + 1 == attempts:
                raise
            time.sleep(.2 * (attempt + 1))


def configuration_files(run, repo):
    from upload import upload_plan
    run = Path(run).resolve()
    _, files = upload_plan(run, repo)
    if 'evaluation_index.json' not in files:
        raise ValueError('configuration publication requires completed evaluation')
    index = json.loads(files['evaluation_index.json'])
    if not any(entry.get('target') == 'final' for entry in index['evaluations']):
        raise ValueError('configuration publication requires a final-checkpoint evaluation')
    if 'README.md' in files:
        files['README.md'] = files['README.md'].replace(b'subfolder="adapter"',
                               f'subfolder="students/{run.name}/adapter"'.encode())
    # The existing allowlist validates adapters, snapshots and portable evaluation paths.
    for name in ('ckpt.pt', 'ckpt_prev.pt', 'checkpoint_info.json'):
        if (run / name).is_file():
            files[name] = run / name  # Stream large recovery checkpoints, do not read them into RAM.
    cfg = json.loads(files['config.json'])
    manifest = {'schema_version': 1, 'run_id': run.name, 'training_hash': cfg['training_hash'],
                'files': {name: sha(value) for name, value in sorted(files.items())}}
    manifest['artifact_hash'] = canonical_hash(manifest)
    return files, manifest


def upload_configuration(run, repo, *, dry_run=False):
    from huggingface_hub import HfApi, hf_hub_download
    from huggingface_hub.errors import EntryNotFoundError
    from upload import stopped_writers
    run = Path(run).resolve()
    with stopped_writers(run):
        files, manifest = configuration_files(run, repo)
        prefix = f'students/{run.name}'
        marker = prefix + '/publication.json'
        if dry_run:
            print('\n'.join(prefix + '/' + name for name in files))
            return manifest
        api = HfApi()
        api.create_repo(repo, repo_type='model', private=True, exist_ok=True)
        info = api.repo_info(repo, repo_type='model')
        if not info.private:
            raise ValueError('experiment results must use a private HF model repo')
        remote = None
        try:
            remote = read_json(hf_hub_download(repo, marker, revision=info.sha, repo_type='model'))
        except EntryNotFoundError:
            pass
        if remote and remote.get('training_hash') != manifest['training_hash']:
            raise ValueError('remote configuration directory belongs to a different training identity')
        if remote == manifest:
            commit_oid = info.sha  # Handles commit success followed by a lost local receipt.
        else:
            operations = {prefix + '/' + k: v for k, v in files.items()}
            # Completion marker and artifacts become visible in the same atomic HF commit.
            operations[marker] = (json.dumps(manifest, indent=2) + '\n').encode()
            commit_oid = commit_files(api, repo, operations, f'Publish completed configuration {run.name}').oid
        receipt = {'repo': repo, 'repo_type': 'model', 'private': True, 'commit_oid': commit_oid,
                   'artifact_hash': manifest['artifact_hash'], 'publication': 'configuration', 'subfolder': prefix,
                   'evaluation_hashes': [e['evaluation_hash'] for e in json.loads(files['evaluation_index.json'])['evaluations']]}
        atomic_json(run / 'upload_receipt.json', receipt)
        print(f'Published {repo}/{prefix} at {commit_oid}')
        return receipt


def add_aggregate_parser(commands):
    p = commands.add_parser('aggregate', help='download completed configurations from a pinned HF revision and aggregate; run in a CPU allocation')
    p.add_argument('--repo', required=True)
    p.add_argument('--revision', default='main', help='resolved once to an exact commit')
    p.add_argument('--out', required=True, help='local output directory')
    p.add_argument('--expected-count', type=int, required=True, help='expected unique trained configurations, e.g. 4 or 16')
    p.add_argument('--specs', nargs='+', help='optional resolved recipes: additionally require exactly their training identities')
    p.add_argument('--publish', action='store_true', help='publish aggregate CSV and provenance to the same private repo')
    p.add_argument('--local', action='store_true', help='explicit laptop/local test execution')


def artifact_path(run, name, blobs):
    """Accept ordinary files and HF snapshot links to this repository's blobs."""
    if (not isinstance(name, str) or '\\' in name
            or any(part in {'', '.', '..'} for part in name.split('/'))):
        raise ValueError(f'unsafe artifact path: {name!r}')
    path = run / name
    if not path.parent.resolve().is_relative_to(run.resolve()):
        raise ValueError(f'unsafe artifact directory: {name!r}')
    resolved = path.resolve()
    if not resolved.is_relative_to(run.resolve()) and not (
            path.is_symlink() and blobs is not None and resolved.parent == blobs):
        raise ValueError(f'unsafe artifact path: {name!r}')
    return path


def aggregate_remote(args):
    import os
    from huggingface_hub import HfApi, snapshot_download
    from aggregate import main as aggregate
    from experiments import expand_recipe
    if not args.local and not os.environ.get('SLURM_JOB_ID'):
        raise ValueError('run aggregation in a CPU Slurm allocation, or use --local on your laptop')
    if args.expected_count <= 0:
        raise ValueError('expected-count must be positive')
    api = HfApi()
    info = api.repo_info(args.repo, repo_type='model', revision=args.revision)
    if not info.private:
        raise ValueError('expected a private experiment repo')
    # Includes complete answers for existing strict provenance verification; excludes all model weights.
    snapshot = Path(snapshot_download(args.repo, repo_type='model', revision=info.sha,
                         allow_patterns=['students/*/publication.json', 'students/*/config.json',
                                         'students/*/DONE', 'students/*/evaluation_index.json', 'students/*/teacher_detection.json',
                                         'students/*/evaluations/**'])).resolve()
    blobs = snapshot.parent.parent / 'blobs' if snapshot.parent.name == 'snapshots' and snapshot.name == info.sha else None
    if blobs is not None and blobs.is_symlink():
        raise ValueError('unsafe Hugging Face blob directory')
    runs = []
    hashes = set()
    for marker in sorted((snapshot / 'students').glob('*/publication.json')):
        if marker.parent.is_symlink() or marker.parent.parent.is_symlink():
            raise ValueError('unsafe published configuration directory')
        artifact_path(marker.parent, marker.name, blobs)
        manifest = read_json(marker)
        if manifest.get('artifact_hash') != canonical_hash({k: v for k, v in manifest.items() if k != 'artifact_hash'}):
            raise ValueError(f'corrupt publication manifest: {marker}')
        if manifest['run_id'] != marker.parent.name or manifest['training_hash'] in hashes:
            raise ValueError('duplicate or inconsistent published training identity')
        files = manifest['files']
        verified = set()
        for name, digest in files.items():
            path = artifact_path(marker.parent, name, blobs)
            required = name in {'config.json', 'DONE', 'evaluation_index.json', 'teacher_detection.json'} or name.startswith('evaluations/')
            if required and (not path.is_file() or sha(path) != digest):
                raise ValueError(f'published evaluation artifact missing or corrupt: {path}')
            if required:
                verified.add(name)
        if not {'config.json', 'DONE', 'evaluation_index.json'} <= verified:
            raise ValueError('publication manifest is missing required configuration artifacts')
        index = read_json(marker.parent / 'evaluation_index.json')
        for evaluation in index['evaluations']:
            generation = evaluation['generation_dir']
            referenced = {evaluation['summary_path'], *(f'{generation}/{name}' for name in
                                                        ('config.json', 'DONE', 'generations.jsonl'))}
            if not referenced <= verified:
                raise ValueError('evaluation index references artifacts outside its verified publication')
        if read_json(marker.parent / 'config.json')['training_hash'] != manifest['training_hash']:
            raise ValueError('published training identity mismatch')
        done = read_json(marker.parent / 'DONE')
        if done.get('training_hash') != manifest['training_hash']:
            raise ValueError('published training completion identity mismatch')
        hashes.add(manifest['training_hash'])
        runs.append(marker.parent)
    if len(runs) != args.expected_count:
        raise ValueError(f'found {len(runs)} completed configurations, expected {args.expected_count}; finish/retry uploads first')
    if args.specs:
        expected = set()
        for filename in args.specs:
            path = Path(filename).resolve()
            expected.update(p['training_hash'] for p in expand_recipe(read_json(path), base_dir=path.parent, ready=True))
        if hashes != expected:
            raise ValueError('published configurations differ from the supplied resolved recipes')
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    rows = aggregate([str(r) for r in runs] + ['--out', str(out / 'summary.csv')])
    if any(r.get('record_type') in {'missing', 'failed'} for r in rows):
        raise ValueError('aggregation contains missing/invalid evaluations; inspect summary.csv')
    provenance = {'repo': args.repo, 'revision': info.sha, 'training_hashes': sorted(hashes),
                  'expected_count': args.expected_count, 'summary_sha256': sha(out / 'summary.csv')}
    atomic_json(out / 'aggregation.json', provenance)
    if args.publish:
        prefix = 'aggregates/' + canonical_hash(provenance)[:16]
        commit = commit_files(api, args.repo, {prefix + '/' + n: out / n for n in ('summary.csv', 'aggregation.json')},
                              'Publish aggregate of completed configurations')
        atomic_json(out / 'upload_receipt.json', {'repo': args.repo, 'commit_oid': commit.oid, 'subfolder': prefix})
    return provenance
