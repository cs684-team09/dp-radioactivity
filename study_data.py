"""Prepare filtered teacher splits in a CPU allocation, publishing pinned inputs before load."""
import argparse
import copy
import json
import os
import subprocess
import sys
from pathlib import Path, PurePosixPath

from experiments import canonical_hash
from hf_data import resolve_file, validate_reference
from pipeline import atomic_json, locked, read_json
from make_splits import SOURCES, EVAL_MD5, build_splits, digest


def add_prepare_parser(commands):
    p = commands.add_parser('prepare', help='download filtered train.jsonl sources, then submit CPU split preparation; writes a pinned recipe')
    p.add_argument('spec')
    p.add_argument('--out', required=True, help='new prepared recipe; use this in the subsequent load command')
    p.add_argument('--data-repo', required=True, help='private HF dataset repo for prepared splits and teacher configs')
    p.add_argument('--eval-heldout', help='reuse an existing held-out file; by default create the established ELI5 set in the CPU job')
    p.add_argument('--eval-repo')
    p.add_argument('--eval-revision', help='exact commit or explicitly chosen branch/tag')
    p.add_argument('--eval-filename', default='eval_heldout.jsonl')
    p.add_argument('--train-size', type=int, default=10000)
    p.add_argument('--validation-size', type=int, default=1000)
    p.add_argument('--dry-run', action='store_true', help='show CPU submission without downloading or creating files')


def submit_preparation(args):
    import shlex
    source = Path(args.spec).resolve()
    out = Path(args.out).resolve()
    if source == out:
        raise ValueError('prepared recipe must differ from its source')
    if args.train_size <= 0 or args.validation_size <= 0:
        raise ValueError('split sizes must be positive')
    spec = read_json(source)
    if spec.get('preparation'):
        raise ValueError('this command accepts already filtered train.jsonl data; paired raw generation recipes use load/submit directly')
    for dataset in spec['datasets']:
        delta = dataset['watermark']['parameters']['delta']
        if delta not in SOURCES or dataset['data']['repo_id'] != SOURCES[delta][0]:
            raise ValueError('prepare supports the pinned filtered core teacher sources; use direct load for other prepared datasets')
        if dataset['data'].get('revision') != SOURCES[delta][1] or dataset['data'].get('filename') != 'train.jsonl':
            raise ValueError('prepare requires the documented pinned raw train.jsonl reference for the selected delta')
    eval_ref = None
    if args.eval_revision and not args.eval_repo:
        raise ValueError('--eval-revision requires --eval-repo')
    if args.eval_repo:
        if not args.eval_revision or args.eval_heldout:
            raise ValueError('provide eval-repo + eval-revision, OR eval-heldout')
        eval_ref = {'repo_id': args.eval_repo, 'revision': args.eval_revision, 'filename': args.eval_filename}
    elif not args.eval_heldout:
        # Reuse real references; unresolved templates trigger deterministic creation.
        candidate = validate_reference(spec['generation']['prompts'], allow_placeholders=True)
        if 'repo_id' in candidate and not candidate['revision'].startswith('REPLACE_'):
            eval_ref = candidate
        elif 'path' in candidate:
            candidate_path = (source.parent / Path(candidate['path']).expanduser()).resolve()
            if candidate_path.is_file():
                args.eval_heldout = str(candidate_path)
    request_path = out.with_suffix('.prepare.json')
    root = Path(__file__).resolve().parent
    command = ['sbatch', '--parsable', '--chdir=' + str(root), '--output=' + str(out.parent / 'prepare-%j.out'),
               str(root / 'cluster/tasks.sbatch'), sys.executable, str(root / 'study_data.py'), '--request', str(request_path)]
    print(shlex.join(command))
    if args.dry_run:
        return command
    from huggingface_hub import HfApi, hf_hub_download
    if os.environ.get('SLURM_JOB_ID'):
        raise ValueError('submit preparation from the login node; splitting itself runs in the CPU batch job')
    inputs = {}
    for delta, (repo, revision, md5) in SOURCES.items():
        inputs[str(delta)] = {'repo_id': repo, 'revision': revision, 'md5': md5,
            'data': hf_hub_download(repo, 'train.jsonl', repo_type='dataset', revision=revision),
            'config': hf_hub_download(repo, 'config.json', repo_type='dataset', revision=revision)}
    generation = None
    if eval_ref:
        info = HfApi().repo_info(eval_ref['repo_id'], repo_type='dataset', revision=eval_ref['revision'])
        eval_ref['revision'] = info.sha
        eval_path = str(resolve_file(eval_ref, offline=False))
        evaluation_source = eval_ref
    elif args.eval_heldout:
        eval_path = str(Path(args.eval_heldout).expanduser().resolve())
        if not Path(eval_path).is_file():
            raise ValueError('held-out file does not exist')
        evaluation_source = {'path': eval_path}
    else:
        # Download once on the login node. Parsing/selection runs only in the CPU allocation.
        repo = 'sentence-transformers/eli5'
        api = HfApi()
        revision = api.repo_info(repo, repo_type='dataset', revision='main').sha
        names = sorted(n for n in api.list_repo_files(repo, repo_type='dataset', revision=revision)
                       if 'pair' in PurePosixPath(n).parts[:-1]
                       and PurePosixPath(n).name.startswith('train') and n.endswith('.parquet'))
        if not names:
            raise ValueError('ELI5 pair/train parquet files were not found; supply an established held-out file explicitly')
        from config import SEED
        evaluation_source = {'repo_id': repo, 'revision': revision, 'config': 'pair', 'split': 'train',
                             'filenames': names, 'selection_seed': SEED, 'selection': 'prep_eli5.py'}
        generation = {'files': [hf_hub_download(repo, n, repo_type='dataset', revision=revision) for n in names],
                      'source': evaluation_source}
        eval_path = str(out.parent / 'evaluation-source' / 'eval_heldout.jsonl')
    request = {'spec': spec, 'out': str(out), 'data_repo': args.data_repo, 'sources': inputs,
               'evaluation': eval_path, 'evaluation_source': evaluation_source,
               'train_size': args.train_size, 'validation_size': args.validation_size}
    if generation:
        request['evaluation_generation'] = generation
    with locked(request_path.with_suffix('.lock')):
        old = read_json(request_path)
        if old and old != request:
            raise ValueError('preparation settings changed; choose a new output directory')
        atomic_json(request_path, request)
        receipt_path = out.with_suffix('.prepare-submission.json')
        if receipt_path.exists():
            raise ValueError('preparation already submitted; inspect its log before explicitly resubmitting study_data.py --request')
        # A requesting record prevents accidental duplicate submission if sbatch's response is lost.
        atomic_json(receipt_path, {'state': 'requesting', 'command': command})
        job = subprocess.check_output(command, text=True).strip().split(';')[0]
        atomic_json(receipt_path, {'state': 'accepted', 'job_id': job, 'command': command})
    print(f'CPU preparation job {job}; after it completes, load {out}')
    return job


def prepare_request(filename, *, local=False):
    from huggingface_hub import HfApi, CommitOperationAdd
    if not local and not os.environ.get('SLURM_JOB_ID'):
        raise ValueError('split computation requires a CPU Slurm allocation')
    request = read_json(filename)
    out = Path(request['out'])
    with locked(out.with_suffix('.prepare-worker.lock')):
        if out.exists():
            receipt = read_json(out.with_suffix('.prepared.json'))
            if not receipt or receipt['request_hash'] != canonical_hash(request) or receipt['recipe_hash'] != canonical_hash(read_json(out)):
                raise ValueError('prepared recipe already exists with different settings or missing receipt')
            return read_json(out)
        train = {}
        configs = {}
        for delta, source in request['sources'].items():
            data = Path(source['data']).read_bytes()
            if digest(data, 'md5') != source['md5']:
                raise ValueError(f'filtered teacher source checksum changed: delta {delta}')
            train[int(delta)] = data
            configs[int(delta)] = Path(source['config']).read_bytes()
            cfg = json.loads(configs[int(delta)])
            if cfg['model'] != request['spec']['teacher']['repo_id'] or cfg['delta'] != int(delta):
                raise ValueError('teacher source metadata differs from recipe')
        evaluation_path = Path(request['evaluation'])
        if request.get('evaluation_generation') and not evaluation_path.exists():
            from prep_eli5 import generate_heldout
            generation = request['evaluation_generation']
            from config import SEED
            if generation['source']['selection_seed'] != SEED:
                raise ValueError('held-out selection seed changed since submission')
            print('Creating held-out questions from pinned ELI5 inputs in the CPU allocation', flush=True)
            generate_heldout(generation['files'], evaluation_path.parent, generation['source'])
        evaluation = evaluation_path.read_bytes()
        if digest(evaluation, 'md5') != EVAL_MD5:
            raise ValueError('held-out file checksum differs from the established prep_eli5.py evaluation set')
        splits = build_splits(train, evaluation, request['train_size'], request['validation_size'])
        files = {f'd{d}/train.jsonl': splits[f'd{d}/train_10k.jsonl'] for d in train}
        files.update({f'd{d}/config.json': data for d, data in configs.items()})
        files.update({n: splits[n] for n in ('validation.jsonl', 'eval_heldout.jsonl')})
        manifest = {'train_size': request['train_size'], 'validation_size': request['validation_size'],
                    'sources': {d: {k: s[k] for k in ('repo_id', 'revision', 'md5')} for d, s in request['sources'].items()},
                    'evaluation_source': request['evaluation_source'],
                    'files': {n: digest(b, 'sha256') for n, b in files.items()}}
        files['splits_manifest.json'] = (json.dumps(manifest, indent=2) + '\n').encode()
        # Retain local split artifacts even when connectivity or publication fails.
        for name, data in files.items():
            path = out.parent / 'prepared-data' / name
            path.parent.mkdir(parents=True, exist_ok=True)
            temp = path.with_suffix(path.suffix + '.tmp')
            temp.write_bytes(data)
            temp.replace(path)
        api = HfApi()
        repo = request['data_repo']
        api.create_repo(repo, repo_type='dataset', private=True, exist_ok=True)
        info = api.repo_info(repo, repo_type='dataset')
        if not info.private:
            raise ValueError('prepared data destination must be private')
        commit = api.create_commit(repo, repo_type='dataset', parent_commit=info.sha,
                                  operations=[CommitOperationAdd(n, b) for n, b in sorted(files.items())],
                                  commit_message='Publish deterministic filtered teacher splits')
        spec = copy.deepcopy(request['spec'])
        def ref(name):
            return {'repo_id': repo, 'revision': commit.oid, 'filename': name}
        for dataset in spec['datasets']:
            delta = dataset['watermark']['parameters']['delta']
            dataset['data'] = ref(f'd{delta:g}/train.jsonl')
        spec['validation'] = ref('validation.jsonl')
        spec['generation']['prompts'] = ref('eval_heldout.jsonl')
        atomic_json(out.with_suffix('.prepared.json'), {'request_hash': canonical_hash(request),
                    'recipe_hash': canonical_hash(spec), 'data_repo': repo, 'revision': commit.oid})
        atomic_json(out, spec)
        print(f'Prepared pinned recipe: {out}; next: python experiments.py load {out} --out {out.parent / "spec.json"}')
        return spec


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--request', required=True)
    p.add_argument('--local', action='store_true')
    a = p.parse_args()
    prepare_request(a.request, local=a.local)
