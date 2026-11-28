"""Small offline tests for split preparation, independent workers, and team publication."""
import copy
import io
import json
import os
import signal
import subprocess
import sys
import tempfile
import types
import unittest
from contextlib import contextmanager, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch, Mock

import experiments
import hf_data
import make_splits
import pipeline
import study_data
import study_results

ROOT = Path(__file__).resolve().parents[1]


class HubError(Exception):
    def __init__(self, status=409):
        self.response = SimpleNamespace(status_code=status)


class Missing(HubError):
    pass


class Add:
    def __init__(self, path_in_repo, path_or_fileobj):
        self.path_in_repo = path_in_repo
        self.path_or_fileobj = path_or_fileobj


@contextmanager
def hub(api=None, download=None, snapshot=None):
    """No network/dependency required: mock exactly the HF methods used."""
    package = types.ModuleType('huggingface_hub')
    package.HfApi = Mock(return_value=api)
    package.CommitOperationAdd = Add
    package.hf_hub_download = download or Mock(side_effect=Missing())
    package.snapshot_download = snapshot or Mock()
    errors = types.ModuleType('huggingface_hub.errors')
    errors.HfHubHTTPError = HubError
    errors.EntryNotFoundError = Missing
    with patch.dict(sys.modules, {'huggingface_hub': package, 'huggingface_hub.errors': errors}):
        yield package


def spec():
    return pipeline.read_json(ROOT / 'experiments/specs/core4-grid.json')


class SelectionTests(unittest.TestCase):
    def test_manual_delta_has_four_modes_and_publication_does_not_change_identity(self):
        original = experiments.expand_recipe(spec())
        self.assertEqual(len(original), 4)
        modified = spec()
        modified['results_repo'] = 'other/results'
        changed = experiments.expand_recipe(modified)
        self.assertEqual([p['training_hash'] for p in original], [p['training_hash'] for p in changed])
        with tempfile.TemporaryDirectory() as folder:
            for plan in original:
                entry = {'run_id': plan['run_id'], 'plans': [plan], 'snapshot_epochs': [1]}
                commands = pipeline.stage_commands({'runs_root': folder}, entry, Path(folder))
                self.assertEqual(commands[-1][0], 'upload:' + spec()['results_repo'])
                self.assertIn('--configuration', commands[-1][1])

    def test_parallel_submits_one_selected_configuration_per_job(self):
        with patch.object(experiments, 'submit_work', return_value={}) as submit, redirect_stdout(io.StringIO()):
            experiments.main(['submit', str(ROOT / 'experiments/specs/core4-grid.json'), '--parallel', '--max-active-jobs', '4', '--dry-run'])
        calls = [c.args[0] for c in submit.call_args_list]
        self.assertEqual(len(calls), 4)
        self.assertEqual(len({c.run_id for c in calls}), 4)
        self.assertTrue(all(c.max_active_jobs == 4 for c in calls))

    def test_nested_hf_config_is_a_sibling(self):
        ref = {'repo_id': 'team/data', 'revision': 'a' * 40, 'filename': 'd2/train.jsonl'}
        self.assertEqual(hf_data.sibling(ref, 'config.json')['filename'], 'd2/config.json')


class PreparationTests(unittest.TestCase):
    def request(self, root):
        sources = {}
        for d in (0, 1, 2, 4):
            rows = [{'question_id': i, 'question': f'Question {i}', 'answer': f'Answer {d} {i}'} for i in range(8)]
            data = root / f'd{d}.jsonl'
            data.write_text(''.join(json.dumps(r) + '\n' for r in rows))
            cfg = root / f'c{d}.json'
            pipeline.atomic_json(cfg, {'model': spec()['teacher']['repo_id'], 'delta': d})
            sources[str(d)] = {'repo_id': f'team/d{d}', 'revision': 'a' * 40,
                              'md5': make_splits.digest(data.read_bytes(), 'md5'), 'data': str(data), 'config': str(cfg)}
        evaluation = root / 'heldout.jsonl'
        evaluation.write_text(json.dumps({'question_id': 100, 'question': 'Held out'}) + '\n')
        request = {'spec': spec(), 'out': str(root / 'prepared.json'), 'data_repo': 'team/inputs', 'sources': sources,
                   'evaluation': str(evaluation), 'evaluation_source': {'path': str(evaluation)}, 'train_size': 4, 'validation_size': 2}
        path = root / 'request.json'
        pipeline.atomic_json(path, request)
        return path, request, evaluation

    def test_offline_split_publishes_configs_and_pinned_recipe_then_reuses(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            path, request, evaluation = self.request(root)
            api = Mock()
            api.repo_info.return_value = SimpleNamespace(private=True, sha='a'*40)
            api.create_commit.return_value = SimpleNamespace(oid='b'*40)
            with hub(api), patch.object(study_data, 'EVAL_MD5', make_splits.digest(evaluation.read_bytes(), 'md5')):
                prepared = study_data.prepare_request(path, local=True)
                self.assertEqual(prepared['datasets'][0]['data']['filename'], f"d{spec()['datasets'][0]['watermark']['parameters']['delta']}/train.jsonl")
                self.assertEqual(prepared['validation']['revision'], 'b'*40)
                self.assertEqual(len((root / 'prepared-data/d0/train.jsonl').read_text().splitlines()), 4)
                self.assertEqual(len((root / 'prepared-data/validation.jsonl').read_text().splitlines()), 2)
                self.assertTrue((root / 'prepared-data/d2/config.json').is_file())
                study_data.prepare_request(path, local=True)
                self.assertEqual(api.create_commit.call_count, 1)
                self.assertEqual(len(experiments.expand_recipe(prepared, ready=True)), 4)

    def test_upload_failure_preserves_local_splits_and_recipe_is_not_ready(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            path, request, evaluation = self.request(root)
            api = Mock()
            api.repo_info.return_value = SimpleNamespace(private=True, sha='a'*40)
            api.create_commit.side_effect = ConnectionError('offline')
            with hub(api), patch.object(study_data, 'EVAL_MD5', make_splits.digest(evaluation.read_bytes(), 'md5')):
                with self.assertRaises(ConnectionError):
                    study_data.prepare_request(path, local=True)
            self.assertTrue((root / 'prepared-data/d0/train.jsonl').is_file())
            self.assertFalse(Path(request['out']).exists())

    def test_checksum_and_question_text_mismatch_fail(self):
        train = {d: (json.dumps({'question_id': 1, 'question': 'Same'}) + '\n' + json.dumps({'question_id': 2, 'question': 'Second'}) + '\n').encode() for d in (0, 2)}
        train[2] = train[2].replace(b'Same', b'Changed')
        with self.assertRaisesRegex(ValueError, 'text differs'):
            make_splits.build_splits(train, b'{}', 1, 1)


class AutomaticEvaluationTests(unittest.TestCase):
    request = PreparationTests.request

    def test_submission_caches_pinned_parquet_without_parsing_on_login(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            recipe = root / 'recipe.json'; pipeline.atomic_json(recipe, spec())
            api = Mock(); api.repo_info.return_value = SimpleNamespace(sha='c'*40)
            api.list_repo_files.return_value = ['pair/train-00001.parquet', 'pair/train-00000.parquet',
                                                'pair/test.parquet', 'triplet/train.parquet', 'README.md']
            download = Mock(side_effect=lambda repo, name, **kw: str(root / name))
            with hub(api, download=download), patch.object(subprocess, 'check_output', return_value='123;cluster\n') as submit, \
                    patch('prep_eli5.generate_heldout') as generate:
                experiments.main(['prepare', str(recipe), '--out', str(root / 'prepared.json'), '--data-repo', 'team/inputs'])
            request = pipeline.read_json(root / 'prepared.prepare.json')
            self.assertEqual(request['evaluation_source']['revision'], 'c'*40)
            self.assertEqual(request['evaluation_source']['filenames'], ['pair/train-00000.parquet', 'pair/train-00001.parquet'])
            self.assertEqual(len(request['evaluation_generation']['files']), 2)
            generate.assert_not_called()
            self.assertIn('tasks.sbatch', str(submit.call_args.args[0]))
            self.assertFalse((root / 'evaluation-source/eval_heldout.jsonl').exists())

    def generated_request(self, root, contents=None):
        path, request, original = self.request(root)
        data = contents or original.read_bytes()
        target = root / 'evaluation-source/eval_heldout.jsonl'
        request['evaluation'] = str(target)
        request['evaluation_source'] = {'repo_id': 'sentence-transformers/eli5', 'revision': 'c'*40, 'selection_seed': 42}
        request['evaluation_generation'] = {'files': ['cached.parquet'], 'source': request['evaluation_source']}
        pipeline.atomic_json(path, request)
        def generate(files, output, source):
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
            return target
        return path, request, data, generate

    def test_cpu_job_generates_then_checks_and_uploads_evaluation(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            path, request, data, generate = self.generated_request(root)
            api = Mock(); api.repo_info.return_value = SimpleNamespace(private=True, sha='a'*40)
            api.create_commit.return_value = SimpleNamespace(oid='b'*40)
            with hub(api), patch('prep_eli5.generate_heldout', side_effect=generate) as generator, \
                    patch.object(study_data, 'EVAL_MD5', make_splits.digest(data, 'md5')):
                prepared = study_data.prepare_request(path, local=True)
                study_data.prepare_request(path, local=True)
            generator.assert_called_once()
            self.assertEqual((root / 'prepared-data/eval_heldout.jsonl').read_bytes(), data)
            self.assertEqual(prepared['generation']['prompts']['revision'], 'b'*40)
            operations = api.create_commit.call_args.kwargs['operations']
            self.assertIn('eval_heldout.jsonl', [op.path_in_repo for op in operations])
            manifest = pipeline.read_json(root / 'prepared-data/splits_manifest.json')
            self.assertEqual(manifest['evaluation_source']['revision'], 'c'*40)

    def test_generated_evaluation_checksum_mismatch_prevents_publication(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            path, request, data, generate = self.generated_request(root)
            api = Mock()
            with hub(api), patch('prep_eli5.generate_heldout', side_effect=generate):
                with self.assertRaisesRegex(ValueError, 'checksum'):
                    study_data.prepare_request(path, local=True)
            api.create_repo.assert_not_called()
            self.assertFalse(Path(request['out']).exists())

    def test_generated_evaluation_overlap_prevents_publication(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            data = (json.dumps({'question_id': 0, 'question': 'Question 0'}) + '\n').encode()
            path, request, data, generate = self.generated_request(root, data)
            api = Mock()
            with hub(api), patch('prep_eli5.generate_heldout', side_effect=generate), \
                    patch.object(study_data, 'EVAL_MD5', make_splits.digest(data, 'md5')):
                with self.assertRaisesRegex(ValueError, 'overlaps'):
                    study_data.prepare_request(path, local=True)
            api.create_repo.assert_not_called()

    def test_selection_preserves_original_order_and_heldout_only_writes(self):
        import prep_eli5
        questions = [f'Why does object number {i} behave this way?' for i in range(5)]
        questions += [questions[0].upper(), 'https://example.com this is a linked question', 'too short']
        with tempfile.TemporaryDirectory() as folder, patch.object(prep_eli5, 'N_HELDOUT', 3):
            path, log = prep_eli5.write_sets(questions, folder, heldout_only=True)
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            self.assertEqual([r['question_id'] for r in rows], [3, 1, 2])
            self.assertEqual(log['removed_duplicate'], 1)
            self.assertEqual(log['removed_url'], 1)
            self.assertFalse((Path(folder) / 'pool.jsonl').exists())
            self.assertFalse(list(Path(folder).glob('*.tmp')))


class PublicationTests(unittest.TestCase):
    def files(self, run):
        files = {'config.json': b'{"training_hash":"abc"}', 'DONE': b'{}',
                 'evaluation_index.json': b'{"evaluations": [{"evaluation_hash":"eval", "target":"final"}]}'}
        manifest = {'schema_version': 1, 'run_id': run.name, 'training_hash': 'abc',
                    'files': {k: study_results.sha(v) for k, v in files.items()}}
        manifest['artifact_hash'] = experiments.canonical_hash(manifest)
        return files, manifest

    def test_commit_conflicts_retry_without_losing_teammates_paths(self):
        api = Mock()
        api.repo_info.return_value = SimpleNamespace(private=True, sha='head')
        api.create_commit.side_effect = [HubError(409), SimpleNamespace(oid='done')]
        with hub(), patch.object(study_results.time, 'sleep'):
            result = study_results.commit_files(api, 'team/results', {'students/A/config.json': b'{}'}, 'publish')
        self.assertEqual(result.oid, 'done')
        self.assertEqual(api.create_commit.call_count, 2)
        for call in api.create_commit.call_args_list:
            self.assertEqual(call.kwargs['operations'][0].path_in_repo, 'students/A/config.json')

    def test_commit_then_receipt_loss_is_recovered_without_another_commit(self):
        with tempfile.TemporaryDirectory() as folder:
            run = Path(folder) / 'student-A'; run.mkdir()
            files, manifest = self.files(run)
            marker = Path(folder) / 'remote.json'; pipeline.atomic_json(marker, manifest)
            api = Mock(); api.repo_info.return_value = SimpleNamespace(private=True, sha='head')
            fake_upload = types.ModuleType('upload')
            @contextmanager
            def stopped(_): yield
            fake_upload.stopped_writers = stopped
            with hub(api, download=Mock(return_value=str(marker))), patch.dict(sys.modules, {'upload': fake_upload}), \
                    patch.object(study_results, 'configuration_files', return_value=(files, manifest)):
                receipt = study_results.upload_configuration(run, 'team/results')
            self.assertEqual(receipt['commit_oid'], 'head')
            api.create_commit.assert_not_called()
            self.assertTrue((run / 'upload_receipt.json').is_file())

    def test_failed_commit_does_not_write_completion_receipt(self):
        with tempfile.TemporaryDirectory() as folder:
            run = Path(folder) / 'student-A'; run.mkdir()
            files, manifest = self.files(run)
            api = Mock(); api.repo_info.return_value = SimpleNamespace(private=True, sha='head')
            api.create_commit.side_effect = InterruptedError('timeout')
            fake_upload = types.ModuleType('upload')
            @contextmanager
            def stopped(_): yield
            fake_upload.stopped_writers = stopped
            with hub(api), patch.dict(sys.modules, {'upload': fake_upload}), patch.object(study_results, 'configuration_files', return_value=(files, manifest)):
                with self.assertRaises(InterruptedError):
                    study_results.upload_configuration(run, 'team/results')
            self.assertFalse((run / 'upload_receipt.json').exists())

    def test_upload_manifest_streams_recovery_checkpoint(self):
        with tempfile.TemporaryDirectory() as folder:
            run = Path(folder); (run / 'ckpt.pt').write_bytes(b'checkpoint')
            fake_upload = types.ModuleType('upload'); fake_upload.upload_plan = Mock(return_value=('model', self.files(run)[0]))
            with patch.dict(sys.modules, {'upload': fake_upload}):
                files, manifest = study_results.configuration_files(run, 'team/results')
            self.assertIsInstance(files['ckpt.pt'], Path)
            self.assertEqual(manifest['files']['ckpt.pt'], study_results.sha(b'checkpoint'))


class AggregationTests(unittest.TestCase):
    def test_download_pins_revision_excludes_weights_and_checks_expected_count(self):
        with tempfile.TemporaryDirectory() as folder:
            api = Mock(); api.repo_info.return_value = SimpleNamespace(private=True, sha='a'*40)
            download = Mock(return_value=folder)
            args = SimpleNamespace(repo='team/results', revision='main', out=folder, expected_count=16, specs=None, publish=False, local=True)
            with hub(api, snapshot=download):
                with self.assertRaisesRegex(ValueError, 'found 0.*expected 16'):
                    study_results.aggregate_remote(args)
            self.assertEqual(download.call_args.kwargs['revision'], 'a'*40)
            patterns = str(download.call_args.kwargs['allow_patterns'])
            self.assertNotIn('ckpt', patterns)
            self.assertNotIn('adapter', patterns)


class UploadWarningTests(unittest.TestCase):
    def test_network_only_warning_records_pending_without_gpu_retry_loop(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            worker = root / 'worker'; worker.mkdir()
            plan = experiments.expand_recipe(spec())[0]
            entry = {'run_id': plan['run_id'], 'training_hash': plan['training_hash'], 'plans': [plan], 'snapshot_epochs': [1]}
            work = {'entries': [entry], 'runs_root': str(root / 'students'), 'repo_root': str(ROOT)}
            def interrupted(w, filename, stop, **kwargs):
                stop.receive(signal.SIGUSR1, None)
                pipeline.atomic_json(worker / 'status.json', {'runs': {}, 'operation': 'upload:' + plan['results_repo'], 'current_run': plan['run_id']})
                raise pipeline.Interrupted()
            torch = types.ModuleType('torch')
            torch.cuda = SimpleNamespace(is_available=lambda: True, device_count=lambda: 1)
            with patch.dict(sys.modules, {'torch': torch}), patch.dict(os.environ, {'SLURM_JOB_ID': '1'}), \
                    patch.object(pipeline, 'load_worklist', return_value=work), \
                    patch.object(pipeline, 'prepare_worklist'), patch.object(pipeline, 'validate_worker_inputs'), \
                    patch.object(pipeline, 'progress_digest', return_value='same'), \
                    patch.object(pipeline, 'run_pipeline', side_effect=interrupted), \
                    patch.object(pipeline, 'arrange_continuation') as continuation:
                result = pipeline.main(['--work-list', str(worker / 'worklist.json')])
            self.assertEqual(result, 75)
            continuation.assert_not_called()
            state = pipeline.read_json(worker / 'status.json')
            self.assertEqual(state['state'], 'upload_pending')
            self.assertIn('--configuration', state['pending_uploads'][0])

    def test_aggregation_publishes_csv_from_pinned_verified_artifacts(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            snapshot = root / 'remote/snapshots' / ('a' * 40)
            blobs = root / 'remote/blobs'; blobs.mkdir(parents=True)
            run = snapshot / 'students/student-A'; run.mkdir(parents=True)
            files = {'config.json': b'{"training_hash":"abc"}', 'DONE': b'{"training_hash":"abc"}',
                     'evaluation_index.json': json.dumps({'evaluations': [{
                         'target': 'final', 'generation_dir': 'evaluations/final',
                         'summary_path': 'evaluations/final/summary.json'}]}).encode(),
                     **{f'evaluations/final/{name}': b'fixture' for name in
                        ('config.json', 'DONE', 'generations.jsonl', 'summary.json')}}
            for name, data in files.items():
                path = run / name
                path.parent.mkdir(parents=True, exist_ok=True)
                blob = blobs / study_results.sha(data)
                blob.write_bytes(data)
                path.symlink_to(os.path.relpath(blob, path.parent))
            manifest = {'run_id': run.name, 'training_hash': 'abc', 'files': {k: study_results.sha(v) for k, v in files.items()}}
            manifest['artifact_hash'] = experiments.canonical_hash(manifest)
            pipeline.atomic_json(run / 'publication.json', manifest)
            api = Mock(); api.repo_info.return_value = SimpleNamespace(private=True, sha='a'*40)
            api.create_commit.return_value = SimpleNamespace(oid='b'*40)
            args = SimpleNamespace(repo='team/results', revision='main', out=str(root / 'aggregate'), expected_count=1, specs=None, publish=True, local=True)
            def aggregate(command):
                Path(command[-1]).write_text('record_type,status\nindividual,complete\n')
                return [{'record_type': 'individual', 'status': 'complete'}]
            with hub(api, snapshot=Mock(return_value=str(snapshot))), patch('aggregate.main', side_effect=aggregate):
                provenance = study_results.aggregate_remote(args)
            self.assertEqual(provenance['revision'], 'a'*40)
            self.assertTrue((root / 'aggregate/aggregation.json').exists())
            operations = api.create_commit.call_args.kwargs['operations']
            self.assertEqual(len(operations), 2)
            self.assertTrue(all(o.path_in_repo.startswith('aggregates/') for o in operations))
            (run / 'config.json').write_text('{}')
            with hub(api, snapshot=Mock(return_value=str(snapshot))):
                with self.assertRaisesRegex(ValueError, 'corrupt'):
                    study_results.aggregate_remote(args)
                # Even with the correct content, arbitrary symlink targets are rejected.
                outside = root / 'outside.json'
                outside.write_bytes(files['config.json'])
                (run / 'config.json').unlink()
                (run / 'config.json').symlink_to(outside)
                with self.assertRaisesRegex(ValueError, 'unsafe artifact path'):
                    study_results.aggregate_remote(args)


if __name__ == '__main__':
    unittest.main()
