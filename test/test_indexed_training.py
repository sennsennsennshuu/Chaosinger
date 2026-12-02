"""集中 .data 的实际读取、反向、Windows worker 与迁移回滚检查。

仅在项目 test 内生成小型合成准备工程；不触碰真实语料或正式训练目录。
测试在真实 env 运行，临时文件会在全部 HDF5 句柄关闭后回收。
"""
from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch.utils.data import DataLoader

from basics.config import PROJECT_ROOT
from basics.controls import registry_hash
from modules.neural.model import NeuralSinger
from modules.neural.objective import NativeObjective
from preprocessing.migrate_indexed import migrate_prepared
from test.test_native_system import synthetic_batch, tiny_config
from training.data import FeatureStore, PreparedDataset, collate_batch, table_fingerprint
from training.runner import inspect_prepared_data
from utils.indexed_datasets import FORMAT, IndexedFeatureWriter


class IndexedTrainingChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(dir='test', prefix='indexed_training_')
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name).resolve().relative_to(PROJECT_ROOT)
        self.config = tiny_config()
        self.config.training.max_batch_frames = 1200
        self.tables = {'vocabulary': {'<pad>': 0, 'zh:a': 1, 'zh:b': 2, 'zh:c': 3, 'zh:d': 4},
                       'speakers': {'fixture': 0}, 'languages': {'zh': 0}}
        torch.manual_seed(123)
        self.values = {key: tensor[0].numpy().copy() for key, tensor in synthetic_batch().items()}
        for key in ('audio_frame_mask', 'phone_mask', 'note_mask'):
            self.values[key] = np.ones(24, dtype=np.bool_)
        for key in ('speaker_id', 'language_id'):
            self.values[key] = np.asarray(0, dtype=np.int64)

    def _build(self, name, *, indexed):
        base = self.root / name
        base.mkdir()
        for key, value in self.tables.items():
            (base / f'{key}.json').write_text(json.dumps(value), encoding='utf-8')
        writer = IndexedFeatureWriter(base / 'features.data') if indexed else None
        if not indexed:
            (base / 'features').mkdir()
        rows = {}
        try:
            for split in ('train', 'valid'):
                uid = f'synthetic:{split}:00000'
                index = hashlib.sha256(uid.encode('utf-8')).hexdigest()
                row = {'schema_version': 1, 'uid': uid, 'dataset': 'synthetic', 'singer': 'fixture',
                       'language': 'zh', 'audio': f'test/{split}.wav', 'group': split, 'split': split,
                       'num_frames': 24, 'phones': ['a', 'b', 'c', 'd'],
                       'registry_hash': registry_hash(), 'table_fingerprint': table_fingerprint(self.tables),
                       'audio_spec': dict(self.config.audio), 'metadata': {'original': '原始标注不变'}}
                if indexed:
                    item = writer.add(index, self.values, uid=uid)
                    row.update(feature=(base / 'features.data').as_posix(), feature_format=FORMAT,
                               feature_index=index, feature_sha256=item['sha256'], feature_bytes=item['bytes'])
                else:
                    path = base / 'features' / f'{index}.npz'
                    np.savez_compressed(path, **self.values)
                    row['feature'] = path.as_posix()
                (base / f'{split}.jsonl').write_text(json.dumps(row, ensure_ascii=False) + '\n', encoding='utf-8')
                rows[split] = row
            if writer is not None:
                writer.finalize()
        finally:
            if writer is not None:
                writer.close()
        report = {'schema_version': 1, 'generator': 'Chaosinger.v2.preprocessing.pipeline',
                  'status': 'ready', 'errors': [], 'warnings': [], 'run_id': 'synthetic',
                  'audio_spec': dict(self.config.audio), 'manifest_counts': {'train': 1, 'valid': 1},
                  'recordings': [{'uid': 'synthetic:train'}, {'uid': 'synthetic:valid'}]}
        if indexed:
            report['feature_storage'] = {'format': FORMAT, 'path': (base / 'features.data').as_posix()}
        (base / 'report.json').write_text(json.dumps(report), encoding='utf-8')
        return base, rows

    def _configuration(self, base):
        config = deepcopy(self.config)
        config.training.prepared_dir = base.as_posix()
        return config

    def _migrate(self, base):
        with redirect_stderr(io.StringIO()):
            return migrate_prepared(self._configuration(base), num_workers=2,
                                    evidence_dir=(self.root / 'evidence').as_posix())

    def test_single_container_train_valid_and_all_tensor_values_equal_legacy(self):
        legacy, _ = self._build('legacy', indexed=False)
        modern, _ = self._build('modern', indexed=True)
        left = PreparedDataset((legacy / 'train.jsonl').as_posix())
        right = PreparedDataset((modern / 'train.jsonl').as_posix())
        self.addCleanup(left.close)
        self.addCleanup(right.close)
        a, b = collate_batch([left[0]]), collate_batch([right[0]])
        for key, value in a.items():
            if isinstance(value, torch.Tensor):
                self.assertTrue(torch.equal(value, b[key]), key)
        inventory = inspect_prepared_data(self._configuration(modern))
        self.assertEqual(len(inventory.metadata['data']['containers']), 1)
        self.assertEqual([len(inventory.records[k]) for k in ('train', 'valid')], [1, 1])
        self.assertFalse(list(modern.rglob('*.npz')))

    def test_real_two_route_loss_gradient_and_adam_step_are_bitwise_equal(self):
        legacy, _ = self._build('legacy', indexed=False)
        modern, _ = self._build('modern', indexed=True)
        datasets = [PreparedDataset((root / 'train.jsonl').as_posix()) for root in (legacy, modern)]
        for dataset in datasets:
            self.addCleanup(dataset.close)
        torch.manual_seed(2026)
        first = NeuralSinger(self.config, 5, 1, 1).train()
        second = deepcopy(first)
        states, losses = [], []
        for model, dataset in zip((first, second), datasets):
            optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4)
            torch.manual_seed(891)
            batch = collate_batch([dataset[0]])
            prediction = model(batch, sample_posterior=True, compute_flow=True, step=9000)
            loss, _ = NativeObjective(self.config)(prediction, batch, step=9000)
            loss.backward()
            self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters()))
            optimizer.step()
            states.append(optimizer.state_dict())
            losses.append(loss.detach())
        self.assertTrue(torch.equal(*losses))
        for key, value in first.state_dict().items():
            self.assertTrue(torch.equal(value, second.state_dict()[key]), key)
        for index in states[0]['state']:
            for key, value in states[0]['state'][index].items():
                self.assertTrue(torch.equal(value, states[1]['state'][index][key]), (index, key))

    def test_real_spawn_workers_after_parent_open_same_file(self):
        modern, _ = self._build('modern', indexed=True)
        dataset = PreparedDataset((modern / 'train.jsonl').as_posix())
        self.addCleanup(dataset.close)
        expected = dataset[0]['mel']
        loader = DataLoader(dataset, batch_size=1, num_workers=2,
                            multiprocessing_context='spawn', collate_fn=collate_batch)
        batches = list(loader)
        self.assertEqual(len(batches), 1)
        self.assertTrue(torch.equal(batches[0]['mel'][0], expected))

    def test_lossless_migration_uses_no_audio_extraction_and_keeps_all_labels(self):
        legacy, original_rows = self._build('legacy', indexed=False)
        with patch('utils.audio.load_audio', side_effect=AssertionError('迁移不允许重读音频')), \
                patch('preprocessing.pitch.RMVPEPitch', side_effect=AssertionError('迁移不允许加载 RMVPE')):
            result = self._migrate(legacy)
        self.assertEqual(result['status'], 'passed')
        self.assertEqual(result['counts'], {'train': 1, 'valid': 1})
        self.assertFalse(result['features_recomputed'])
        self.assertFalse(list(legacy.rglob('*.npz')))
        self.assertTrue(Path(result['previous_build']).is_dir())
        for split in ('train', 'valid'):
            row = json.loads((legacy / f'{split}.jsonl').read_text(encoding='utf-8'))
            for key, value in original_rows[split].items():
                if key != 'feature':
                    self.assertEqual(row[key], value, key)
            with FeatureStore() as store:
                values = store.read(row)
            for key in self.values:
                self.assertEqual(values[key].dtype, self.values[key].dtype)
                self.assertEqual(values[key].tobytes(), self.values[key].tobytes())

    def test_migration_write_failure_preserves_original_published_bytes(self):
        legacy, _ = self._build('legacy', indexed=False)
        before = {p.relative_to(legacy): p.read_bytes() for p in legacy.rglob('*') if p.is_file()}
        with patch.object(IndexedFeatureWriter, 'add', side_effect=OSError('模拟磁盘写入失败')), \
                self.assertRaises(OSError):
            self._migrate(legacy)
        self.assertEqual(before, {p.relative_to(legacy): p.read_bytes() for p in legacy.rglob('*') if p.is_file()})
        self.assertFalse(list(self.root.glob('.*.prepare.lock')))

    def test_failed_actual_training_inspection_rolls_back_entire_publication(self):
        legacy, _ = self._build('legacy', indexed=False)
        before = {p.relative_to(legacy): p.read_bytes() for p in legacy.rglob('*') if p.is_file()}
        with patch('training.runner.inspect_prepared_data', side_effect=ValueError('模拟真实验收失败')), \
                self.assertRaises(ValueError):
            self._migrate(legacy)
        self.assertEqual(before, {p.relative_to(legacy): p.read_bytes() for p in legacy.rglob('*') if p.is_file()})
        self.assertTrue(list(self.root.glob('.*.indexed-failed-*')))

    def test_interrupt_after_each_real_rename_restores_previous_bytes(self):
        # 真实执行改名后再抛中断，覆盖“磁盘已变、Python标志尚未写入”的窗口。
        for interrupt_stage in ('backup', 'publish'):
            with self.subTest(interrupt_stage=interrupt_stage):
                legacy, _ = self._build('legacy_' + interrupt_stage, indexed=False)
                before = {p.relative_to(legacy): p.read_bytes() for p in legacy.rglob('*') if p.is_file()}
                original_rename = Path.rename
                triggered = []

                def rename(path, target):
                    result = original_rename(path, target)
                    correct_stage = (interrupt_stage == 'backup' and path.name == legacy.name
                                     or interrupt_stage == 'publish' and '.indexed-' in path.name
                                     and Path(target).name == legacy.name)
                    if correct_stage and not triggered:
                        triggered.append(True)
                        raise KeyboardInterrupt('改名已执行后的真实中断')
                    return result

                with patch.object(Path, 'rename', rename), self.assertRaises(KeyboardInterrupt):
                    self._migrate(legacy)
                self.assertTrue(triggered)
                self.assertEqual(before, {p.relative_to(legacy): p.read_bytes()
                                         for p in legacy.rglob('*') if p.is_file()})

    def test_wrong_index_or_digest_is_not_accepted(self):
        modern, rows = self._build('modern', indexed=True)
        for key, value in (('feature_index', '0' * 64), ('feature_sha256', '0' * 64), ('feature_bytes', 1)):
            with self.subTest(key=key), FeatureStore() as store, self.assertRaises(ValueError):
                store.read({**rows['train'], key: value})

    def test_previous_build_ownership_uses_directory_entry_attributes(self):
        from preprocessing.pipeline import _existing_build_is_owned
        legacy, _ = self._build('legacy', indexed=False)
        original_is_file = Path.is_file

        def no_per_feature_stat(path, *args, **kwargs):
            if path.parent.name == 'features':
                raise AssertionError('平铺旧特征不能重新逐Path查询文件属性')
            return original_is_file(path, *args, **kwargs)

        with patch.object(Path, 'is_file', no_per_feature_stat):
            _existing_build_is_owned((PROJECT_ROOT / legacy).resolve())
        # 提速必须保留所有权门槛，未知内容仍然拒绝整目录替换。
        (legacy / 'features' / 'unowned.bin').write_bytes(b'unknown')
        with self.assertRaises(ValueError):
            _existing_build_is_owned((PROJECT_ROOT / legacy).resolve())

    def test_windows_busy_directory_resumes_closed_candidate_without_rewriting_arrays(self):
        from preprocessing.migrate_indexed import resume_prepared_publication
        legacy, _ = self._build('legacy', indexed=False)
        original_rename = Path.rename

        def busy(path, target):
            if path.name == legacy.name:
                raise PermissionError('模拟资源管理器目录占用')
            return original_rename(path, target)

        with patch.object(Path, 'rename', busy), self.assertRaises(PermissionError):
            self._migrate(legacy)
        candidate = next(self.root.glob('.legacy.indexed-*')) / 'features.data'
        before = candidate.read_bytes()
        with patch.object(IndexedFeatureWriter, 'add', side_effect=AssertionError('恢复不能重写数组')), \
                redirect_stderr(io.StringIO()):
            result = resume_prepared_publication(self._configuration(legacy),
                                                evidence_dir=(self.root / 'evidence').as_posix())
        self.assertEqual(result['status'], 'passed')
        self.assertEqual(before, (legacy / 'features.data').read_bytes())
        self.assertTrue(result['resumed_candidate_labels_and_receipts_verified'])
        self.assertEqual(result['phrases'], 2)

    def test_resume_rejects_changed_candidate_label_and_retains_old_build(self):
        from preprocessing.migrate_indexed import resume_prepared_publication
        legacy, _ = self._build('legacy', indexed=False)
        original_rename = Path.rename

        def busy(path, target):
            if path.name == legacy.name:
                raise PermissionError('模拟资源管理器目录占用')
            return original_rename(path, target)

        with patch.object(Path, 'rename', busy), self.assertRaises(PermissionError):
            self._migrate(legacy)
        before = {p.relative_to(legacy): p.read_bytes() for p in legacy.rglob('*') if p.is_file()}
        manifest = next(self.root.glob('.legacy.indexed-*')) / 'train.jsonl'
        row = json.loads(manifest.read_text(encoding='utf-8'))
        row['metadata']['original'] = '不能接受被改写的标签'
        manifest.write_text(json.dumps(row), encoding='utf-8')
        with redirect_stderr(io.StringIO()), self.assertRaises(ValueError):
            resume_prepared_publication(self._configuration(legacy),
                                        evidence_dir=(self.root / 'evidence').as_posix())
        self.assertEqual(before, {p.relative_to(legacy): p.read_bytes() for p in legacy.rglob('*') if p.is_file()})

    def test_failed_terminal_progress_does_not_leave_passed_receipt_after_rollback(self):
        import preprocessing.migrate_indexed as migration
        legacy, _ = self._build('legacy', indexed=False)
        original_json = migration._json

        def failing_progress(path, value):
            if path.name == 'migration_progress.json' and value.get('status') == 'passed':
                raise OSError('模拟最终进度写入失败')
            return original_json(path, value)

        with patch.object(migration, '_json', failing_progress), self.assertRaises(OSError):
            self._migrate(legacy)
        self.assertTrue((legacy / 'features').is_dir())
        self.assertFalse((self.root / 'evidence/completion.json').exists())

    def test_interrupt_after_terminal_commit_keeps_actual_passed_build(self):
        import preprocessing.migrate_indexed as migration
        legacy, _ = self._build('legacy', indexed=False)
        original_json = migration._json

        def interrupted(path, value):
            original_json(path, value)
            if path.name == 'completion.json':
                raise KeyboardInterrupt('模拟终态原子替换已成功后的中断')

        with patch.object(migration, '_json', interrupted), self.assertRaises(KeyboardInterrupt):
            self._migrate(legacy)
        self.assertTrue((legacy / 'features.data').is_file())
        receipt = json.loads((self.root / 'evidence/completion.json').read_text(encoding='utf-8'))
        self.assertEqual(receipt['status'], 'passed')
        self.assertEqual(receipt['report_sha256'], hashlib.sha256((legacy / 'report.json').read_bytes()).hexdigest())


if __name__ == '__main__':
    unittest.main()
