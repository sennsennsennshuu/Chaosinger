"""冻结缓存提速的 CPU 门禁；临时缓存只写本项目 artifacts，退出即释放清理。

覆盖每条首次验签、不可变快路径、默认逐次审计、错误上抛、进程隔离、
spawn 序列化、显式关闭及 persistent worker 的 (epoch, index) 确定性。
不加载分析/训练网络，不启用 GPU，不修改生产绑定或已有回归测试。
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import pickle
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np
import torch
from torch.utils.data import DataLoader

from basics.config import project_path
from preprocessing import v3_cache
from preprocessing.v3_cache import FrozenFeatureReader, V3FeatureCache
from preprocessing.v3_features import extract_features
from test.test_v3_preprocessing import TABLES, fixture
from training.v3_data import FrameBatchSampler, V3Dataset


def _spawn_reader_probe(reader, connection):
    """真实 spawn 子进程独立验签；只回传小型证据，finally 释放所有资源。"""
    result = {}
    try:
        torch.set_num_threads(2)
        clean_start = not reader._handles and not reader._verified_uids and reader._pid is None
        with mock.patch.object(v3_cache, 'validate_feature_arrays',
                               wraps=v3_cache.validate_feature_arrays) as validation:
            for uid in ('a', 'a', 'b', 'b'):
                reader[uid]
            result = {'pid': os.getpid(), 'owner_pid': reader._pid, 'clean_start': clean_start,
                      'validation_count': validation.call_count, 'handles': len(reader._handles),
                      'verified': sorted(reader._verified_uids)}
    except Exception as error:
        result = {'pid': os.getpid(), 'error_type': type(error).__name__, 'error': str(error)}
    finally:
        handles = tuple(reader._handles.values())
        reader.close()
        result['closed'] = all(handle.closed for handle in handles)
        connection.send(result)
        connection.close()


class _EpochIndexSampler:
    """保持同一 loader，逐轮发送明确 epoch，故意包含重复 index 验证快路径。"""
    def __init__(self):
        self.epoch = 0

    def __iter__(self):
        return iter((self.epoch, index) for index in (1, 0, 1))

    def __len__(self):
        return 3


def _context_config(mode='once'):
    """旧式 SimpleNamespace 夹具只声明消费字段，避免依赖正在并行扩展的配置类。"""
    return SimpleNamespace(
        training=SimpleNamespace(cache_verify_mode=mode, seed=1729, context_prob_zero=0.,
            context_neighbor_prob=1., context_min_seconds=.20, context_neighbor_min_seconds=.30,
            context_max_seconds=.70, context_sp_min_seconds=.15, context_sp_max_seconds=.30),
        analysis=SimpleNamespace(neighbor_max_gap_seconds=.20),
        audio={'sample_rate': 44100, 'hop_size': 512})


class FrozenFeatureSpeedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.arrays = extract_features(**fixture(seconds=.84))

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix='test_v3_speed_cache_', dir='artifacts')
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name).resolve().relative_to(Path.cwd().resolve())
        self.binding = {'test_only': True, 'revision': 1, 'fixture': 'v3_speed_cache_cpu'}
        self.cache = V3FeatureCache(self.root.as_posix(), dataset_stage='pretrain',
                                   binding=self.binding, tables=deepcopy(TABLES))
        self.binding = deepcopy(self.cache.binding)  # 使用写入器实际补齐并封存的完整测试绑定。
        for index, (uid, split) in enumerate((('a', 'train'), ('b', 'train'), ('v', 'valid'))):
            arrays = {name: value.copy() for name, value in self.arrays.items()}
            arrays['mel'] += index * .01
            self.cache.put(uid, arrays, input_sha256=str(index + 1) * 64, split=split,
                provenance={'source_record': {'prev_uid': 'a' if uid == 'b' else None,
                    'source_audio': 'test_only_original.wav', 'source_start_s': index * .9,
                    'source_end_s': index * .9 + .84}},
                sample_metadata={'dataset_name': 'test_speed', 'label_mode': 'full_label',
                    'quality_tier': 'standard', 'stages': ['pretrain']})
        self.cache.mark_complete(['a', 'b', 'v'])
        self.manifest = (self.root / 'manifest.json').as_posix()

    def reader(self, mode='once', **kwargs):
        result = FrozenFeatureReader(self.manifest, verify=False, verify_mode=mode,
                                     fixture_binding=self.binding, **kwargs)
        self.addCleanup(result.close)
        return result

    def corrupt_part(self, uid='a', role='features'):
        """保持文件长度，翻转指定块的中间字节，避免只测试长度门禁。"""
        part = self.cache._current()['items'][uid]['payloads'][role]
        with (self.root / part['file']).open('r+b') as handle:
            offset = part['offset'] + part['size_bytes'] // 2
            handle.seek(offset)
            value = handle.read(1)
            handle.seek(offset)
            handle.write(bytes([value[0] ^ 1]))

    def assert_item_equal(self, left, right):
        self.assertEqual(set(left), set(right))
        for name, value in left.items():
            if isinstance(value, torch.Tensor):
                self.assertTrue(torch.equal(value, right[name]), name)
            else:
                self.assertEqual(value, right[name], name)

    def test_default_is_every_read_and_invalid_modes_fail_before_io(self):
        reader = FrozenFeatureReader(self.manifest, verify=False, fixture_binding=self.binding)
        self.addCleanup(reader.close)
        self.assertEqual(reader.verify_mode, 'every_read')
        for mode in (None, True, '', 'ONCE', 'never', {}):
            with self.subTest(mode=mode), mock.patch.object(v3_cache, 'input_path',
                    side_effect=AssertionError('非法策略不能先触碰路径')):
                with self.assertRaisesRegex(ValueError, 'verify_mode'):
                    FrozenFeatureReader(self.manifest, verify_mode=mode)

    def test_handle_identity_accepts_windows_birthtime_but_keeps_posix_change_time(self):
        # Windows 的 fstat 可能缺失 ctime；birthtime 才是两种查询一致的创建时间。
        path_info = SimpleNamespace(st_dev=1, st_ino=2, st_size=3, st_mtime_ns=4,
                                    st_ctime_ns=5, st_birthtime_ns=5)
        handle_info = SimpleNamespace(**vars(path_info))
        handle_info.st_ctime_ns = -11644473600000000000
        with mock.patch.object(v3_cache.os, 'name', 'nt'):
            self.assertEqual(v3_cache._stat_identity(path_info), v3_cache._stat_identity(handle_info))
        with mock.patch.object(v3_cache.os, 'name', 'posix'):
            self.assertNotEqual(v3_cache._stat_identity(path_info), v3_cache._stat_identity(handle_info))

    def test_open_race_rejects_another_file_and_closes_the_rejected_handle(self):
        reader = self.reader()
        real_open = Path.open
        redirected = []

        def open_other(path, *args, **kwargs):
            # 模拟 stat 之后、open 之前发生文件替换，不能只修复 Windows 误报而漏掉真替换。
            if path == reader.root / 'features.data':
                handle = real_open(reader.root / 'analysis.data', *args, **kwargs)
                redirected.append(handle)
                return handle
            return real_open(path, *args, **kwargs)

        with mock.patch.object(Path, 'open', new=open_other):
            with self.assertRaisesRegex(ValueError, '打开期间已变化'):
                reader['a']
        self.assertTrue(redirected)
        self.assertTrue(all(handle.closed for handle in redirected))
        self.assertNotIn('a', reader._verified_uids)

    def test_first_concurrent_reads_share_initialization_and_verify_once(self):
        reader = self.reader()
        first_entered, second_started = threading.Event(), threading.Event()
        release, parallel_initialization = threading.Event(), threading.Event()
        real_unchanged = reader._unchanged
        initialization_count = 0
        counter_lock = threading.Lock()

        def pause_initialization():
            nonlocal initialization_count
            if reader._pid is None:
                with counter_lock:
                    initialization_count += 1
                    current = initialization_count
                if current == 1:
                    first_entered.set()
                    if not release.wait(5):
                        raise TimeoutError('首个读取未及时解除阻塞')
                else:
                    parallel_initialization.set()
            real_unchanged()

        def second_read():
            second_started.set()
            return reader['a']

        with mock.patch.object(reader, '_unchanged', side_effect=pause_initialization), \
             mock.patch.object(v3_cache, 'validate_feature_arrays',
                               wraps=v3_cache.validate_feature_arrays) as validation, \
             ThreadPoolExecutor(max_workers=2) as executor:
            first = executor.submit(reader.__getitem__, 'a')
            try:
                self.assertTrue(first_entered.wait(5))
                second = executor.submit(second_read)
                self.assertTrue(second_started.wait(5))
                self.assertFalse(parallel_initialization.wait(.25), '首次初始化并发重建了锁')
            finally:
                release.set()
            np.testing.assert_array_equal(first.result(timeout=5)['mel'], second.result(timeout=5)['mel'])
            self.assertEqual(validation.call_count, 1)

    def test_close_after_pid_change_does_not_wait_for_parent_thread_lock(self):
        reader = self.reader()
        reader['a']
        handles = tuple(reader._handles.values())
        acquired, release = threading.Event(), threading.Event()

        def hold_parent_lock():
            with reader._io_lock:
                acquired.set()
                if not release.wait(5):
                    raise TimeoutError('父线程锁未及时释放')

        with ThreadPoolExecutor(max_workers=2) as executor:
            holder = executor.submit(hold_parent_lock)
            self.assertTrue(acquired.wait(5))
            try:
                # 模拟 fork 后仅剩主线程，父进程其它线程持有的锁不应进入子进程关闭路径。
                with mock.patch.object(v3_cache.os, 'getpid', return_value=os.getpid() + 100000):
                    executor.submit(reader.close).result(timeout=1)
            finally:
                release.set()
            holder.result(timeout=5)
        self.assertTrue(all(handle.closed for handle in handles))

    def test_once_verifies_each_uid_once_and_reuses_two_readonly_handles(self):
        reader = self.reader()
        self.assertEqual(reader._handles, {})
        real_hash = hashlib.sha256
        with mock.patch.object(v3_cache.hashlib, 'sha256', wraps=real_hash) as digest, \
             mock.patch.object(v3_cache, 'validate_feature_arrays',
                               wraps=v3_cache.validate_feature_arrays) as structure, \
             mock.patch.object(v3_cache, '_validate_table_ids',
                               wraps=v3_cache._validate_table_ids) as table, \
             mock.patch.object(reader, '_unchanged', wraps=reader._unchanged) as unchanged:
            reader['a']
            first = (digest.call_count, structure.call_count, table.call_count, unchanged.call_count)
            self.assertGreaterEqual(first[0], 3)  # 整体身份及两块实际字节 SHA 均要验证。
            self.assertEqual(first[1:3], (1, 1))
            handles = dict(reader._handles)
            for _ in range(3):
                reader['a']
            self.assertEqual(first, (digest.call_count, structure.call_count,
                                    table.call_count, unchanged.call_count))
            reader['b']
            self.assertGreater(digest.call_count, first[0])
            self.assertEqual((structure.call_count, table.call_count), (2, 2))
            self.assertEqual(set(reader._verified_uids), {'a', 'b'})
            for role, handle in handles.items():
                self.assertIs(reader._handles[role], handle)
                self.assertFalse(handle.writable())
            self.assertEqual(len(handles), 2)

    def test_verified_hot_read_has_no_stat_open_hash_or_structure_work(self):
        reader = self.reader()
        original = reader['a']
        # 所有重复验证入口均改为抛错，确认快路径真的省掉工作，而非只改变统计字段。
        with mock.patch.object(Path, 'stat', side_effect=AssertionError('重复 stat')), \
             mock.patch.object(Path, 'open', side_effect=AssertionError('重复 open')), \
             mock.patch.object(v3_cache.hashlib, 'sha256', side_effect=AssertionError('重复 SHA')), \
             mock.patch.object(v3_cache, 'validate_feature_arrays', side_effect=AssertionError('重复结构')), \
             mock.patch.object(v3_cache, '_validate_table_ids', side_effect=AssertionError('重复 ID 表')), \
             mock.patch.object(v3_cache, '_part_path', side_effect=AssertionError('重复区间检查')), \
             mock.patch.object(reader, '_unchanged', side_effect=AssertionError('重复文件身份')):
            for _ in range(3):
                actual = reader['a']
                for name in original:
                    np.testing.assert_array_equal(original[name], actual[name])

    def test_returned_arrays_are_independent_even_when_handles_are_reused(self):
        reader = self.reader()
        first = reader['a']
        first['mel'][:] = 123.
        np.testing.assert_array_equal(reader['a']['mel'], self.arrays['mel'])

    def test_every_read_repeats_full_verification(self):
        reader = self.reader('every_read')
        with mock.patch.object(v3_cache, 'validate_feature_arrays',
                               wraps=v3_cache.validate_feature_arrays) as structure, \
             mock.patch.object(v3_cache.hashlib, 'sha256', wraps=hashlib.sha256) as digest, \
             mock.patch.object(reader, '_unchanged', wraps=reader._unchanged) as unchanged:
            reader['a']
            counts = (digest.call_count, unchanged.call_count)
            reader['a']
            self.assertEqual(structure.call_count, 2)
            self.assertGreater(digest.call_count, counts[0])
            self.assertEqual(unchanged.call_count, counts[1] + 2)

    def test_tamper_before_first_read_is_rejected_in_both_modes(self):
        self.corrupt_part()
        for mode in ('once', 'every_read'):
            with self.subTest(mode=mode):
                reader = self.reader(mode)
                with self.assertRaisesRegex(ValueError, 'SHA256'):
                    reader['a']
                self.assertNotIn('a', reader._verified_uids)

    def test_verify_true_keeps_full_startup_storage_sha_check(self):
        self.corrupt_part()
        with self.assertRaisesRegex(ValueError, 'SHA256'):
            FrozenFeatureReader(self.manifest, verify=True, verify_mode='once',
                                fixture_binding=self.binding)

    def test_once_keeps_startup_binding_gate_even_with_verify_false(self):
        with mock.patch.object(v3_cache, '_validate_reader_binding',
                               side_effect=ValueError('当前 producer 不匹配')) as binding:
            with self.assertRaisesRegex(ValueError, 'producer'):
                self.reader()
            binding.assert_called_once()

    def test_unseen_uid_detects_mutation_after_another_uid_was_verified(self):
        reader = self.reader()
        reader['a']
        self.corrupt_part('b')
        with self.assertRaisesRegex(ValueError, '已变化|SHA256 损坏'):
            reader['b']
        self.assertNotIn('b', reader._verified_uids)

    def test_every_read_detects_tamper_after_successful_read(self):
        reader = self.reader('every_read')
        reader['a']
        self.corrupt_part()
        # 快速写入可能落在文件系统时间戳精度内；无论身份或块 SHA 均须拒绝。
        with self.assertRaisesRegex(ValueError, '已变化|SHA256 损坏'):
            reader['a']

    def test_once_rejects_manifest_structure_mismatch_on_first_read(self):
        document = json.loads(Path(self.manifest).read_text(encoding='utf-8'))
        document['items']['a']['num_frames'] += 1
        Path(self.manifest).write_text(v3_cache.canonical_json(document), encoding='utf-8')
        reader = self.reader()
        with self.assertRaisesRegex(ValueError, '样本形状'):
            reader['a']
        self.assertNotIn('a', reader._verified_uids)

    def test_failed_id_validation_does_not_grant_once_exemption(self):
        reader = self.reader()
        with mock.patch.object(v3_cache, '_validate_table_ids', side_effect=ValueError('ID 表错误')):
            with self.assertRaisesRegex(ValueError, 'ID 表'):
                reader['a']
        self.assertNotIn('a', reader._verified_uids)
        with mock.patch.object(v3_cache, 'validate_feature_arrays',
                               wraps=v3_cache.validate_feature_arrays) as validation:
            reader['a']
            validation.assert_called_once()
        self.assertIn('a', reader._verified_uids)

    def test_io_and_short_read_errors_propagate_and_force_revalidation(self):
        reader = self.reader()
        for failure in ('io', 'short', 'decode'):
            reader['a']
            with self.subTest(failure=failure):
                if failure == 'io':
                    patch = mock.patch.object(reader, '_read_part', side_effect=OSError('真实磁盘错误'))
                    error = OSError
                elif failure == 'short':
                    patch = mock.patch.object(reader, '_read_part', return_value=b'')
                    error = ValueError
                else:
                    size = reader._entries['a']['payloads']['features']['size_bytes']
                    patch = mock.patch.object(reader, '_read_part', return_value=b'x' * size)
                    error = ValueError
                with patch, self.assertRaises(error):
                    reader['a']
                self.assertNotIn('a', reader._verified_uids)
                with mock.patch.object(v3_cache, 'validate_feature_arrays',
                                       wraps=v3_cache.validate_feature_arrays) as validation:
                    reader['a']
                    validation.assert_called_once()

    def test_caller_cannot_replace_verified_entry_or_load_unknown_uid(self):
        reader = self.reader()
        reader['a']
        entry = deepcopy(reader.entries[0])
        entry['num_frames'] += 1
        with self.assertRaisesRegex(ValueError, '冻结清单不同'):
            reader.load_entry(entry)
        with self.assertRaises(KeyError):
            reader['does-not-exist']

    def test_switching_modes_clears_old_exemptions(self):
        reader = self.reader()
        reader['a']
        reader.verify_mode = 'every_read'
        self.assertFalse(reader._verified_uids)
        reader.verify_mode = 'once'
        with mock.patch.object(v3_cache, 'validate_feature_arrays',
                               wraps=v3_cache.validate_feature_arrays) as validation:
            reader['a']
            validation.assert_called_once()
        with self.assertRaisesRegex(ValueError, 'verify_mode'):
            reader.verify_mode = 'never'

    def test_pickle_has_no_handles_locks_or_verified_uids_and_preserves_parent(self):
        parent = self.reader()
        parent['a']
        handles = tuple(parent._handles.values())
        restored = pickle.loads(pickle.dumps(parent))
        self.addCleanup(restored.close)
        self.assertEqual(restored._handles, {})
        self.assertEqual(restored._verified_uids, set())
        self.assertIsNone(restored._io_lock)
        self.assertIsNone(restored._pid)
        with mock.patch.object(v3_cache, 'validate_feature_arrays',
                               wraps=v3_cache.validate_feature_arrays) as validation:
            restored['a']
            validation.assert_called_once()
        restored.close()
        self.assertTrue(all(not handle.closed for handle in handles))
        parent['a']

    def test_changed_pid_discards_handles_and_verified_state(self):
        reader = self.reader()
        reader['a']
        inherited = tuple(reader._handles.values())
        # 模拟 fork 后的 PID 变化，不把父进程的已验集合带入另一个进程。
        with mock.patch.object(v3_cache.os, 'getpid', return_value=os.getpid() + 100000), \
             mock.patch.object(v3_cache, 'validate_feature_arrays',
                               wraps=v3_cache.validate_feature_arrays) as validation:
            reader['a']
            validation.assert_called_once()
        self.assertTrue(all(handle.closed for handle in inherited))
        self.assertTrue(all(not handle.closed for handle in reader._handles.values()))

    def test_close_releases_handles_is_idempotent_and_arrays_survive(self):
        reader = self.reader()
        arrays = reader['a']
        handles = tuple(reader._handles.values())
        reader.close()
        reader.close()
        self.assertTrue(all(handle.closed for handle in handles))
        self.assertEqual(reader._handles, {})
        self.assertFalse(reader._verified_uids)
        np.testing.assert_array_equal(arrays['mel'], self.arrays['mel'])
        with self.assertRaisesRegex(ValueError, '已关闭'):
            reader['a']
        with self.assertRaisesRegex(ValueError, '已关闭'):
            with reader:
                pass

    def test_context_manager_closes_after_consumer_exception(self):
        reader = self.reader()
        with self.assertRaisesRegex(RuntimeError, '消费者'):
            with reader:
                reader['a']
                handles = tuple(reader._handles.values())
                raise RuntimeError('消费者失败')
        self.assertTrue(all(handle.closed for handle in handles))

    def test_spawn_workers_verify_independently_and_close(self):
        reader = self.reader()
        reader['a']
        context = multiprocessing.get_context('spawn')
        workers = []
        try:
            for _ in range(2):
                receiver, sender = context.Pipe(duplex=False)
                process = context.Process(target=_spawn_reader_probe, args=(reader, sender))
                process.start()
                sender.close()
                workers.append((process, receiver))
            results = []
            for process, receiver in workers:
                self.assertTrue(receiver.poll(45), 'spawn worker 未及时返回')
                results.append(receiver.recv())
                process.join(timeout=5)
                self.assertEqual(process.exitcode, 0)
            self.assertEqual(len({result['pid'] for result in results}), 2)
            for result in results:
                self.assertNotIn('error', result, result)
                self.assertNotEqual(result['pid'], os.getpid())
                self.assertEqual(result['owner_pid'], result['pid'])
                self.assertTrue(result['clean_start'])
                self.assertEqual(result['validation_count'], 2)
                self.assertEqual(result['handles'], 2)
                self.assertEqual(result['verified'], ['a', 'b'])
                self.assertTrue(result['closed'])
            self.assertIn('a', reader._verified_uids)
            self.assertTrue(all(not handle.closed for handle in reader._handles.values()))
        finally:
            for process, receiver in workers:
                if process.is_alive():
                    process.terminate()
                process.join(timeout=5)
                receiver.close()

    def test_spawn_worker_rechecks_frozen_identity_before_using_parent_exemptions(self):
        reader = self.reader()
        reader['a']
        with Path(self.manifest).open('ab') as handle:
            handle.write(b' ')
        context = multiprocessing.get_context('spawn')
        receiver, sender = context.Pipe(duplex=False)
        process = context.Process(target=_spawn_reader_probe, args=(reader, sender))
        process.start()
        sender.close()
        try:
            self.assertTrue(receiver.poll(45), 'spawn worker 未及时返回')
            result = receiver.recv()
            process.join(timeout=5)
            self.assertEqual(process.exitcode, 0)
            self.assertEqual(result['error_type'], 'ValueError')
            self.assertIn('已变化', result['error'])
            self.assertTrue(result['closed'])
        finally:
            if process.is_alive():
                process.terminate()
            process.join(timeout=5)
            receiver.close()

    def test_dataset_applies_config_to_shared_real_reader_and_releases_it(self):
        reader = self.reader('every_read')
        config = _context_config('once')
        train = V3Dataset(self.manifest, reader=reader, config=config)
        valid = V3Dataset(self.manifest, reader=reader, split='valid', config=config)
        self.assertIs(train.reader, valid.reader)
        self.assertEqual(reader.verify_mode, 'once')
        train[(2, 0)]
        handles = tuple(reader._handles.values())
        train.close()
        valid.close()
        self.assertTrue(all(handle.closed for handle in handles))

    def test_dataset_constructs_reader_with_mode_and_legacy_config_falls_back_safely(self):
        original_init = FrozenFeatureReader.__init__
        created_modes = []

        def fixture_init(instance, *args, **kwargs):
            # 只在测试内显式注入 test_only 绑定，不改变任何正式入口验签条件。
            created_modes.append(kwargs['verify_mode'])
            original_init(instance, *args, fixture_binding=self.binding, **kwargs)

        with mock.patch.object(FrozenFeatureReader, '__init__', new=fixture_init):
            configured = V3Dataset(self.manifest, split='valid', config=_context_config('once'))
            self.addCleanup(configured.close)
            legacy = _context_config()
            del legacy.training.cache_verify_mode
            fallback = V3Dataset(self.manifest, split='valid', config=legacy)
            self.addCleanup(fallback.close)
        self.assertEqual(created_modes, ['once', 'every_read'])
        self.assertEqual(fallback.reader.verify_mode, 'every_read')
        supplied = self.reader()
        without_config = V3Dataset(self.manifest, split='valid', reader=supplied)
        self.assertEqual(without_config.reader.verify_mode, 'once')

    def test_dataset_memory_fixture_needs_no_mode_or_close_interface(self):
        real = self.reader()
        memory = SimpleNamespace(path=project_path(self.manifest), manifest=real.manifest,
                                 entries=real.entries)
        dataset = V3Dataset(self.manifest, reader=memory, split='valid',
                            config=_context_config('once'))
        self.assertIs(dataset.reader, memory)
        dataset.close()
        with self.assertRaisesRegex(ValueError, 'cache_verify_mode'):
            V3Dataset(self.manifest, reader=memory, split='valid', config=_context_config('never'))

    def test_real_path_and_readonly_handle_identities_match_for_both_data_files(self):
        """直接覆盖当前 Windows/Python 的 stat/fstat 差异，不以模拟属性代替实文件。"""
        for role in ('features', 'analysis'):
            with self.subTest(role=role):
                path = self.root / (role + '.data')
                with path.open('rb', buffering=0) as handle:
                    path_identity = v3_cache._stat_identity(path.stat())
                    handle_identity = v3_cache._stat_identity(os.fstat(handle.fileno()))
                    self.assertEqual(path_identity, handle_identity,
                        f'{role} 的路径/只读句柄身份不一致：'
                        f'stat={path_identity!r}, fstat={handle_identity!r}')

    def test_first_read_checks_both_payload_shas_without_metadata_help(self):
        """只改变实际返回的块字节；文件元数据未动，首读仍必须拒绝任一块的损坏。"""
        for mode in ('once', 'every_read'):
            for target_role in ('features', 'analysis'):
                with self.subTest(mode=mode, role=target_role):
                    reader = self.reader(mode)
                    original_read = reader._read_part

                    def corrupt_read(role, part):
                        payload = original_read(role, part)
                        if role == target_role:
                            changed = bytearray(payload)
                            changed[len(changed) // 2] ^= 1
                            return bytes(changed)
                        return payload

                    with mock.patch.object(reader, '_read_part', side_effect=corrupt_read), \
                         mock.patch.object(v3_cache, 'validate_feature_arrays',
                                           wraps=v3_cache.validate_feature_arrays) as structure:
                        with self.assertRaisesRegex(ValueError, 'SHA256'):
                            reader['a']
                        structure.assert_not_called()
                    self.assertNotIn('a', reader._verified_uids)
                    # 失败不能授予 once 豁免；恢复真实读取后必须重新完整验证。
                    with mock.patch.object(v3_cache, 'validate_feature_arrays',
                                           wraps=v3_cache.validate_feature_arrays) as structure:
                        reader['a']
                        structure.assert_called_once()
                    reader.close()

    def test_every_read_checks_payload_sha_after_success_without_metadata_help(self):
        """已成功读取的条目也逐次验块 SHA，不能只依赖 stat 发现篡改。"""
        for target_role in ('features', 'analysis'):
            with self.subTest(role=target_role):
                reader = self.reader('every_read')
                reader['a']
                original_read = reader._read_part

                def corrupt_read(role, part):
                    payload = original_read(role, part)
                    if role == target_role:
                        changed = bytearray(payload)
                        changed[len(changed) // 2] ^= 1
                        return bytes(changed)
                    return payload

                with mock.patch.object(reader, '_read_part', side_effect=corrupt_read):
                    with self.assertRaisesRegex(ValueError, 'SHA256'):
                        reader['a']
                reader.close()

    def test_pickled_once_reader_rechecks_all_frozen_files_before_payload_io(self):
        """无需新进程即可检查 spawn 的反序列化入口：旧豁免不得绕过文件身份重查。"""
        for filename in ('manifest.json', 'tables.json', 'features.data', 'analysis.data'):
            with self.subTest(file=filename):
                parent = self.reader()
                parent['a']
                restored = pickle.loads(pickle.dumps(parent))
                self.addCleanup(restored.close)
                self.assertEqual(restored._io_locks, {})
                self.assertFalse(restored._verified_uids)
                path = self.root / filename
                original_size = path.stat().st_size
                try:
                    with path.open('ab') as handle:
                        handle.write(b' ')
                    with mock.patch.object(restored, '_read_part',
                            side_effect=AssertionError('身份验证失败前不应读取特征块')):
                        with self.assertRaisesRegex(ValueError, '已变化'):
                            restored['a']
                    self.assertFalse(restored._verified_uids)
                    self.assertFalse(restored._handles)
                finally:
                    restored.close()
                    parent.close()
                    # 每个子用例还原自己的临时文件内容，不触碰生产缓存或历史目录。
                    with path.open('r+b') as handle:
                        handle.truncate(original_size)

    def test_sampler_resume_replays_context_after_uncommitted_prefetch(self):
        """以真实采样器状态恢复未提交批次；预取、pickle、跨轮次均不能改变前窗。"""
        dataset = V3Dataset(self.manifest, reader=self.reader(), config=_context_config())
        reference = V3Dataset(self.manifest, reader=self.reader('every_read'),
                              config=_context_config('every_read'))
        dataset.set_epoch(999)
        arguments = dict(lengths=dataset.budget_lengths, max_frames=max(dataset.budget_lengths),
                         max_size=1, seed=1729, epoch_indices=True)
        sampler = FrameBatchSampler(**arguments)
        for epoch in (0, 1):
            with self.subTest(epoch=epoch):
                plan = list(sampler)
                self.assertEqual(len(plan), 2)
                before_prefetch = deepcopy(sampler.state_dict())
                # 模拟已经预取全部样本，但只有首个批次成功完成训练并提交。
                prefetched = [[dataset[key] for key in batch] for batch in plan]
                self.assertEqual(sampler.state_dict(), before_prefetch)
                for batch, items in zip(plan, prefetched):
                    for key, item in zip(batch, items):
                        self.assertEqual(key[0], epoch)
                        self.assertGreater(int(item['context_frames']), 0)
                        self.assert_item_equal(item, reference[key])
                sampler.commit()
                checkpoint = deepcopy(sampler.state_dict())
                self.assertEqual(checkpoint['cursor'], 1)
                resumed_sampler = FrameBatchSampler(**arguments)
                resumed_sampler.load_state_dict(checkpoint)
                resumed = pickle.loads(pickle.dumps(dataset))
                self.addCleanup(resumed.close)
                resumed.set_epoch(12345)
                pending = list(resumed_sampler)
                self.assertEqual(pending, plan[1:])
                self.assertEqual(resumed_sampler.state_dict(), checkpoint)
                try:
                    for batch, expected in zip(pending, prefetched[1:]):
                        for key, item in zip(batch, expected):
                            self.assert_item_equal(resumed[key], item)
                        resumed_sampler.commit()
                        sampler.commit()
                    self.assertEqual(resumed_sampler.state_dict(), sampler.state_dict())
                finally:
                    resumed.close()
                sampler.next_epoch()

    def test_startup_rejects_tables_changed_after_manifest_validation(self):
        """回归启动竞态：表的 SHA 校验与冻结身份之间发生改变，不能接受新身份为基线。

        在 load_manifest 完成校验后、reader 冻结表身份前注入变更，同时覆盖
        once/every_read。必须在构造阶段拒绝；不跳过、不屏蔽失败。
        """
        path = self.root / 'tables.json'
        original_tables = path.read_bytes()
        original_load = v3_cache.load_manifest

        def change_tables_after_validation(*args, **kwargs):
            document = original_load(*args, **kwargs)
            changed = json.loads(original_tables)
            changed['schema_version'] = 4
            path.write_text(v3_cache.canonical_json(changed), encoding='utf-8')
            return document

        for mode in ('once', 'every_read'):
            with self.subTest(mode=mode):
                try:
                    with mock.patch.object(v3_cache, 'load_manifest',
                                           side_effect=change_tables_after_validation):
                        with self.assertRaises(ValueError,
                                msg='启动期间变更 tables.json 必须拒绝，不能冻结变更后的身份'):
                            self.reader(mode)
                finally:
                    path.write_bytes(original_tables)

    def test_persistent_spawn_loader_preserves_epoch_index_and_resume_results(self):
        reference = V3Dataset(self.manifest, reader=self.reader('every_read'),
                              config=_context_config('every_read'))
        dataset = V3Dataset(self.manifest, reader=self.reader(), config=_context_config('once'))
        self.assertEqual(dataset.identity, reference.identity)
        dataset[(0, 0)]  # 先在父进程打开句柄，Windows spawn 仍必须可以安全序列化。
        dataset.set_epoch(999)
        sampler = _EpochIndexSampler()
        loader = DataLoader(dataset, batch_size=None, sampler=sampler, num_workers=2,
                            multiprocessing_context='spawn', persistent_workers=True,
                            pin_memory=False, prefetch_factor=1)
        worker_pids = None
        try:
            for epoch in (0, 3):
                sampler.epoch = epoch
                actual = list(loader)
                current_pids = tuple(worker.pid for worker in loader._iterator._workers)
                if worker_pids is None:
                    worker_pids = current_pids
                else:
                    self.assertEqual(worker_pids, current_pids)
                for index, item in zip((1, 0, 1), actual):
                    self.assert_item_equal(item, reference[(epoch, index)])
                # 新建消费者等价于按保存的 (epoch,index) 恢复，不依赖 worker 内游标。
                resumed = V3Dataset(self.manifest, reader=self.reader(),
                                    config=_context_config('once'))
                self.assert_item_equal(actual[1], resumed[(epoch, 0)])
        finally:
            if loader._iterator is not None:
                loader._iterator._shutdown_workers()


if __name__ == '__main__':
    unittest.main(verbosity=2)
