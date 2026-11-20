"""Teacher diagnostics reuse the detector on exact training answers; no network/model required."""
import copy
import json
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import detect
import hf_data
import pipeline
from experiments import canonical_hash
from tests.test_study_workflow import hub


class ToyWatermark:
    """Deterministic tiny green lists for testing report wiring without torch."""
    def __init__(self, spec, size):
        key = spec['parameters']['key']
        self.green = SimpleNamespace(gamma=.25, mask=lambda prev: [tok % 4 == (prev + key) % 4 for tok in range(size)])
    def events(self, ids):
        return zip(ids[:-1], ids[1:])


class TeacherDetectionTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.root = Path(self.directory.name)
        self.run = self.root / 'student'; self.run.mkdir()
        teacher = {'model': 'fixture/teacher', 'key': 7, 'gamma': .25, 'delta': 2, 'vocab_size': 128, 'watermark': None}
        self.cfg = {'teacher': teacher, 'training_hash': 'training', 'n_examples': 2, 'sources': {}}
        self.data = self.root / 'd2'; self.data.mkdir()
        self.write_data(self.data, teacher, 3)
        for key, name in [('training', 'train.jsonl'), ('teacher', 'config.json')]:
            path = self.data / name
            self.cfg['sources'][key] = hf_data.file_metadata({'path': str(path)}, path)
        pipeline.atomic_json(self.run / 'config.json', self.cfg)
        self.options = dict(budgets=[10, 30, 50000], wrong_keys=[42], order_seeds=[0], min_tokens=1, min_answer_tokens=0)
        self.patch = patch.object(detect, 'create_watermark', side_effect=ToyWatermark)
        self.patch.start()

    def tearDown(self):
        self.patch.stop()
        self.directory.cleanup()

    def write_data(self, folder, cfg, stride):
        pipeline.atomic_json(folder / 'config.json', cfg)
        rows = []
        for qid in (90, 1):
            ids = [(qid + stride * i) % 128 for i in range(80)]
            rows.append({'question_id': qid, 'question': f'Question {qid}', 'answer': 'Teacher answer', 'token_ids': ids,
                         'num_answer_tokens': len(ids), 'finished_with_eos': True})
        (folder / 'train.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in rows))

    def test_teacher_answers_correct_wrong_keys_and_insufficient_budget(self):
        # No student generations.jsonl exists: this must read the supervised teacher data.
        with patch.object(detect, 'detection_report', wraps=detect.detection_report) as scorer:
            report = detect.teacher_detection(self.run, **self.options)
        self.assertEqual([r['question_id'] for r in scorer.call_args.args[0]], [90, 1])
        self.assertEqual([r['prompt_index'] for r in scorer.call_args.args[0]], [0, 1])
        self.assertEqual(report['correct_key_check'], 'detected')
        keys = report['evidence']['keys']
        self.assertTrue(keys[0]['curves'][0]['detected'])
        self.assertTrue(keys[0]['full_pool']['detected'])
        self.assertEqual(keys[0]['full_pool']['green_fraction'], 1.0)
        self.assertGreater(keys[0]['full_pool']['eligible_events'], 30)
        self.assertFalse(keys[1]['curves'][0]['detected'])
        self.assertEqual(keys[0]['curves'][-1]['status'], 'insufficient_evidence')
        self.assertIsNone(keys[0]['curves'][-1]['detected'])
        self.assertEqual(report['analysis_input']['training_source']['sha256'], self.cfg['sources']['training']['sha256'])
        self.assertEqual(hf_data.teacher_detection_result(self.run, self.cfg), report)

    def test_cached_report_reused_but_changed_training_bytes_are_rejected(self):
        detect.teacher_detection(self.run, **self.options)
        with patch.object(detect, 'detection_report', side_effect=AssertionError('must reuse')):
            detect.teacher_detection(self.run, **self.options)
        with (self.data / 'train.jsonl').open('a') as handle:
            handle.write('\n')
        with self.assertRaisesRegex(ValueError, 'actual training'):
            detect.teacher_detection(self.run, **self.options)

    def test_matched_clean_control_and_wrong_control_metadata(self):
        clean = self.root / 'clean'; clean.mkdir()
        cfg = {**self.cfg['teacher'], 'delta': 0}
        self.write_data(clean, cfg, 1)
        report = detect.teacher_detection(self.run, clean_data=str(clean / 'train.jsonl'), **self.options)
        curve = report['clean_control']['evidence']['keys'][0]['curves'][0]
        self.assertFalse(curve['detected'])
        pipeline.atomic_json(clean / 'config.json', {**cfg, 'delta': 2})
        with self.assertRaisesRegex(ValueError, 'delta 0'):
            detect.teacher_detection(self.run, clean_data=str(clean / 'train.jsonl'), **self.options)

    def test_report_provenance_tampering_rejected(self):
        report = detect.teacher_detection(self.run, **self.options)
        report['analysis_input']['training_source']['sha256'] = 'other'
        report['analysis_hash'] = canonical_hash(report['analysis_input'])
        pipeline.atomic_json(self.run / 'teacher_detection.json', report)
        with self.assertRaisesRegex(ValueError, 'actual training'):
            hf_data.teacher_detection_result(self.run, self.cfg)

    def test_cli_backfills_without_training_or_generation(self):
        report = detect.main(['--teacher-run', str(self.run), '--budgets', '10', '30', '--wrong-keys', '42',
                              '--order-seeds', '0', '--min-answer-tokens', '0'])
        self.assertEqual(report['data_role'], 'teacher_training_answers')
        self.assertTrue((self.run / 'teacher_detection.json').is_file())
        self.assertFalse((self.run / 'generations.jsonl').exists())

    def sibling_run(self, name, cfg=None):
        run = self.root / name
        run.mkdir()
        cfg = copy.deepcopy(cfg or self.cfg)
        cfg['training_hash'] = name
        pipeline.atomic_json(run / 'config.json', cfg)
        return run

    def test_four_concurrent_students_compute_teacher_evidence_once(self):
        runs = [self.sibling_run(f'student-{i}') for i in range(4)]
        original = detect.detection_report
        def slow_score(*args, **kwargs):
            time.sleep(.05)  # Make competing workers overlap while the first owns the lock.
            return original(*args, **kwargs)
        with patch.object(detect, 'detection_report', side_effect=slow_score) as scorer:
            with ThreadPoolExecutor(max_workers=4) as executor:
                reports = list(executor.map(lambda run: detect.teacher_detection(run, **self.options), runs))
        self.assertEqual(scorer.call_count, 1)
        self.assertTrue(all(report == reports[0] for report in reports))
        self.assertEqual(len(list((self.root / 'teacher-detection').glob('*/summary.json'))), 1)
        for run in runs:
            self.assertEqual(hf_data.teacher_detection_result(run, self.cfg), reports[0])

    def test_sixteen_students_four_deltas_compute_four_reports(self):
        runs = []
        for delta in (0, 1, 2, 4):
            data = self.root / f'source-{delta}'; data.mkdir()
            teacher = {**self.cfg['teacher'], 'delta': delta}
            self.write_data(data, teacher, 3)
            cfg = copy.deepcopy(self.cfg)
            cfg['teacher'] = teacher
            cfg['sources'] = {key: hf_data.file_metadata({'path': str(data / name)}, data / name)
                              for key, name in [('training', 'train.jsonl'), ('teacher', 'config.json')]}
            runs.extend(self.sibling_run(f'student-d{delta}-{mode}', cfg) for mode in ('standard', 'eps1', 'eps3', 'eps8'))
        with patch.object(detect, 'detection_report', wraps=detect.detection_report) as scorer:
            for run in runs:
                detect.teacher_detection(run, **self.options)
        self.assertEqual(scorer.call_count, 4)
        self.assertEqual(len(list((self.root / 'teacher-detection').glob('*/summary.json'))), 4)

    def test_changed_detector_settings_get_their_own_shared_report(self):
        other = self.sibling_run('student-other')
        with patch.object(detect, 'detection_report', wraps=detect.detection_report) as scorer:
            detect.teacher_detection(self.run, **self.options)
            detect.teacher_detection(other, **{**self.options, 'budgets': [20, 40]})
            detect.teacher_detection(other, **{**self.options, 'budgets': [20, 40]})
        self.assertEqual(scorer.call_count, 2)

    def test_existing_report_seeds_cache_without_detection(self):
        report = detect.teacher_detection(self.run, **self.options)
        cache = self.root / 'teacher-detection' / report['analysis_hash'] / 'summary.json'
        cache.unlink()
        with patch.object(detect, 'detection_report', side_effect=AssertionError('must promote existing report')):
            self.assertEqual(detect.teacher_detection(self.run, **self.options), report)
            other = self.sibling_run('student-other')
            self.assertEqual(detect.teacher_detection(other, **self.options), report)
        self.assertTrue(cache.is_file())

    def test_interrupted_computation_does_not_seal_incomplete_cache(self):
        with patch.object(detect, 'detection_report', side_effect=InterruptedError('timeout')):
            with self.assertRaises(InterruptedError):
                detect.teacher_detection(self.run, **self.options)
        self.assertFalse(list((self.root / 'teacher-detection').glob('*/summary.json')))
        other = self.sibling_run('student-other')
        report = detect.teacher_detection(other, **self.options)
        self.assertEqual(report['status'], 'complete')

    def test_upload_allowlist_includes_validated_teacher_report(self):
        detect.teacher_detection(self.run, **self.options)
        adapter = self.run / 'adapter'; adapter.mkdir()
        (adapter / 'adapter_model.safetensors').write_bytes(b'fixture')
        (adapter / 'metadata.json').write_text('{}')
        (self.run / 'DONE').write_text('{}')
        with hub():
            import upload
            with patch.object(upload, 'verify_adapter', return_value=({'training_hash': 'training'}, {'adapter_model.safetensors': 'hash'})), \
                    patch.object(upload, 'student_card', return_value='fixture'):
                _, files = upload.upload_plan(self.run, 'team/results')
        self.assertIn('teacher_detection.json', files)


if __name__ == '__main__':
    unittest.main()
