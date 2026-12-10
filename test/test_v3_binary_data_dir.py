"""binary_data_dir 专项行为回归；只用 CPU、小数组和真实项目内临时目录。

覆盖缓存安全边界、双 data 实际写读、训练阶段默认接线与显式路径优先级。
不修改正式 YAML，不加载分析/训练模型，不访问 GPU 或云端；本测试创建的目录
均独占并在结束后清理，链接权限不足时仅跳过对应真实文件系统用例。
"""
from __future__ import annotations

import contextlib
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np
import yaml

from basics import config as config_module
from basics.config import (PROJECT_ROOT, Config, artifact_path, config_from_dict,
                           load_config, prepared_cache_path)
from preprocessing.v3_cache import (V3FeatureCache, FrozenFeatureReader, _output_path,
                                    load_item, load_manifest)
from test.test_v3_preprocessing import TABLES, fixture_arrays
from training.transfer import configure_stage


class BinaryCachePathTests(unittest.TestCase):
    """所有拒绝均经过生产路径校验器，不在测试中复制校验规则。"""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix='test_binary_paths_', dir='test')
        self.addCleanup(temporary.cleanup)
        self.scratch = Path(temporary.name).resolve()

    def test_binary_stages_and_nested_caches_are_allowed(self):
        for stage in ('pretrain', 'finetune'):
            for suffix in ('', '/explicit/cache'):
                value = f'data/binary/{stage}{suffix}'
                with self.subTest(value=value):
                    self.assertEqual(_output_path(value), PROJECT_ROOT / value)

    def test_old_artifact_caches_are_allowed(self):
        for value in ('artifacts/data', 'artifacts/data/pretrain', 'artifacts/data/finetune',
                      'artifacts/v3_features', 'artifacts/custom_cache'):
            with self.subTest(value=value):
                self.assertEqual(_output_path(value), PROJECT_ROOT / value)

    def test_binary_base_is_configuration_only(self):
        self.assertEqual(prepared_cache_path('data/binary', allow_base=True),
                         PROJECT_ROOT / 'data/binary')
        for value in ('data/binary', 'artifacts', 'data'):
            with self.subTest(value=value), self.assertRaises(ValueError):
                _output_path(value)

    def test_raw_and_arbitrary_data_directories_are_rejected(self):
        for value in ('data/full_label', 'data/full_label/source/cache', 'data/no_label/cache',
                      'data/cache', 'data/other/pretrain', 'data/binary_other/pretrain',
                      'data/binary/full_label', 'data/binary/no_label', 'data/binary/custom'):
            with self.subTest(value=value), self.assertRaises(ValueError):
                _output_path(value)

    def test_absolute_and_project_external_paths_are_rejected(self):
        for value in ('../v3/data/binary/pretrain', '../v3-flash/artifacts/cache',
                      '/tmp/artifacts/cache', r'C:\outside\artifacts\cache',
                      r'C:artifacts\cache', r'\\server\share\artifacts\cache'):
            with self.subTest(value=value), self.assertRaises(ValueError):
                _output_path(value)

    def test_parent_traversal_is_rejected_even_when_target_is_inside(self):
        for value in ('artifacts/../artifacts/cache', 'artifacts/../data/binary/pretrain',
                      'data/binary/pretrain/../finetune',
                      r'data\binary\pretrain\..\finetune'):
            with self.subTest(value=value), self.assertRaises(ValueError):
                _output_path(value)

    def test_windows_aliases_and_alternate_streams_are_rejected(self):
        for value in ('data/binary/pretrain/name.', 'data/binary/pretrain/name ',
                      'data/binary/pretrain/name:stream', 'artifacts/cache:stream',
                      'data/binary/pretrain/.. /cache', 'data/binary/pretrain/\0'):
            with self.subTest(value=repr(value)), self.assertRaises(ValueError):
                _output_path(value)

    def test_invalid_types_and_empty_paths_are_rejected(self):
        for value in (None, 3, False, '', ' ', Path('.')):
            with self.subTest(value=value), self.assertRaises(ValueError):
                _output_path(value)

    def test_backslash_paths_share_the_same_cache_boundary(self):
        self.assertEqual(_output_path(r'data\binary\pretrain\cache'),
                         PROJECT_ROOT / 'data/binary/pretrain/cache')

    def test_general_artifact_path_is_not_widened(self):
        for value in ('data/binary', 'data/binary/pretrain', 'data/binary/finetune/cache'):
            with self.subTest(value=value), self.assertRaises(ValueError):
                artifact_path(value)
        self.assertEqual(artifact_path('artifacts/checkpoints/variance'),
                         PROJECT_ROOT / 'artifacts/checkpoints/variance')

    def test_prepared_config_and_binary_alias_accept_safe_cache_paths(self):
        for value in ('data/binary', 'data/binary/pretrain', 'data/binary/finetune/cache',
                      'artifacts/custom_cache'):
            for values in ({'training': {'prepared_dir': value}}, {'binary_data_dir': value}):
                with self.subTest(value=value, keys=list(values)):
                    config = config_from_dict({'schema_version': 3, **values})
                    self.assertEqual(config.training.prepared_dir, value)

    def test_prepared_config_refuses_unsafe_cache_paths(self):
        for value in ('data/full_label', 'data/no_label/cache', 'data/other',
                      '../v3/artifacts/cache', 'data/binary/pretrain/../finetune'):
            with self.subTest(value=value), self.assertRaises(ValueError):
                config_from_dict({'schema_version': 3, 'training': {'prepared_dir': value}})

    def test_other_writable_config_fields_keep_artifact_only_validation(self):
        for name in ('output_dir', 'init_checkpoint', 'variance_checkpoint'):
            with self.subTest(name=name), self.assertRaises(ValueError):
                config_from_dict({'schema_version': 3,
                                  'training': {name: 'data/binary/pretrain/checkpoint.pt'}})

    def test_cache_validation_does_not_create_directories(self):
        with mock.patch.object(Path, 'mkdir', side_effect=AssertionError('校验不得创建目录')):
            _output_path('data/binary/pretrain/test_absent_cache')
            config_from_dict({'schema_version': 3,
                              'training': {'prepared_dir': 'data/binary/pretrain'}})

    def test_symlink_components_are_rejected_even_for_internal_targets(self):
        for value in ('data', 'data/binary', 'data/binary/pretrain',
                      'data/binary/pretrain/alias'):
            flagged = self.scratch / value
            # 确定性覆盖每一级检查；真实文件系统链接另有独立用例。
            with self.subTest(value=value), mock.patch.object(config_module, 'PROJECT_ROOT', self.scratch):
                with mock.patch.object(Path, 'is_symlink', autospec=True,
                                       side_effect=lambda path: path == flagged):
                    with self.assertRaisesRegex(ValueError, '链接|junction'):
                        _output_path('data/binary/pretrain/alias/cache')

    def test_junction_components_are_rejected_even_for_internal_targets(self):
        for value in ('data', 'data/binary', 'data/binary/finetune',
                      'data/binary/finetune/alias', 'artifacts', 'artifacts/alias'):
            flagged = self.scratch / value
            requested = 'artifacts/alias/cache' if value.startswith('artifacts') else 'data/binary/finetune/alias/cache'
            with self.subTest(value=value), mock.patch.object(config_module, 'PROJECT_ROOT', self.scratch):
                with mock.patch.object(Path, 'is_junction', autospec=True,
                                       side_effect=lambda path: path == flagged):
                    with self.assertRaisesRegex(ValueError, '链接|junction'):
                        _output_path(requested)

    def test_real_symlink_alias_is_rejected(self):
        target = self.scratch / 'data/binary/pretrain/target'
        target.mkdir(parents=True)
        alias = target.parent / 'alias'
        try:
            alias.symlink_to(target, target_is_directory=True)
        except OSError as error:
            self.skipTest(f'当前卷不支持创建真实 symlink：{error}')
        with mock.patch.object(config_module, 'PROJECT_ROOT', self.scratch):
            with self.assertRaisesRegex(ValueError, '链接|junction'):
                _output_path('data/binary/pretrain/alias/cache')

    @unittest.skipUnless(os.name == 'nt', '真实 junction 用例仅适用于 Windows')
    def test_real_junction_alias_is_rejected(self):
        import _winapi
        target = self.scratch / 'data/binary/pretrain/target'
        target.mkdir(parents=True)
        alias = target.parent / 'alias'
        try:
            _winapi.CreateJunction(str(target), str(alias))
        except OSError as error:
            self.skipTest(f'当前卷不支持创建真实 junction：{error}')
        with mock.patch.object(config_module, 'PROJECT_ROOT', self.scratch):
            with self.assertRaisesRegex(ValueError, '链接|junction'):
                _output_path('data/binary/pretrain/alias/cache')


class BinaryCacheReadWriteTests(unittest.TestCase):
    """双 data 块、封口清单和训练 Dataset 均真实执行；模型输出由小数组提供。"""

    @classmethod
    def setUpClass(cls):
        cls.arrays = fixture_arrays()

    def create_cache(self, stage='pretrain', *, legacy=False, complete=True):
        parent = Path('artifacts/test_binary_cache') if legacy else Path('data/binary') / stage
        created = []
        current = parent
        while not current.exists():
            created.append(current)
            current = current.parent
        parent.mkdir(parents=True, exist_ok=True)

        def remove_created_parents():
            # 只删除本次新增且仍为空的父目录；并发新增的数据或目录原样保留。
            for path in created:
                try:
                    path.rmdir()
                except OSError:
                    break

        self.addCleanup(remove_created_parents)
        temporary = tempfile.TemporaryDirectory(prefix='test_binary_cache_', dir=parent)
        self.addCleanup(temporary.cleanup)
        relative = Path(temporary.name).resolve().relative_to(PROJECT_ROOT).as_posix()
        cache = V3FeatureCache(relative, dataset_stage=stage, tables=TABLES,
                               binding={'test_only': 'binary_path_roundtrip'})
        metadata = {'dataset_name': 'binary_fixture', 'label_mode': 'full_label',
                    'quality_tier': 'high', 'stages': ['pretrain', 'finetune']}
        cache.put('binary_fixture:item', self.arrays, input_sha256='a' * 64,
                  sample_metadata=metadata)
        if complete:
            cache.mark_complete(['binary_fixture:item'])
        return cache

    def assert_roundtrip(self, cache):
        from training.v3_data import V3Dataset
        manifest = cache.path.relative_to(PROJECT_ROOT).as_posix()
        document = load_manifest(manifest, fixture_binding=cache.binding)
        item = load_item(manifest, 'binary_fixture:item', fixture_binding=cache.binding)
        reader = FrozenFeatureReader(manifest, fixture_binding=cache.binding)
        self.assertTrue(document['complete'])
        self.assertEqual(document['dataset_stage'], cache.dataset_stage)
        self.assertEqual(document['state_contract']['state_dim'], 32)
        self.assertEqual(document['feature_contract']['supervised_observation_dimensions'], 117)
        for name in ('mel', 'f0', 'physical_targets'):
            np.testing.assert_equal(item[name], self.arrays[name])
            np.testing.assert_equal(reader['binary_fixture:item'][name], self.arrays[name])
        for role in ('features', 'analysis'):
            self.assertGreater((cache.root / f'{role}.data').stat().st_size, 0)
        dataset = V3Dataset(manifest, stage=cache.dataset_stage, reader=reader)
        self.assertEqual(len(dataset), 1)

    def test_pretrain_binary_cache_roundtrip_and_training_read(self):
        self.assert_roundtrip(self.create_cache('pretrain'))

    def test_finetune_binary_cache_roundtrip_and_training_read(self):
        self.assert_roundtrip(self.create_cache('finetune'))

    def test_legacy_artifact_cache_roundtrip_and_training_read(self):
        self.assert_roundtrip(self.create_cache(legacy=True))

    def test_binary_cache_stage_contract_is_still_strict(self):
        cache = self.create_cache()
        document = json.loads(cache.path.read_bytes())
        document['dataset_stage'] = 'finetune'
        cache.path.write_text(json.dumps(document), encoding='utf-8')
        manifest = cache.path.relative_to(PROJECT_ROOT).as_posix()
        with self.assertRaisesRegex(ValueError, '阶段.*不一致'):
            load_manifest(manifest, verify=False, fixture_binding=cache.binding)

    def test_unsealed_binary_cache_is_rejected_by_training_reader(self):
        cache = self.create_cache(complete=False)
        manifest = cache.path.relative_to(PROJECT_ROOT).as_posix()
        with self.assertRaisesRegex(ValueError, '封口'):
            FrozenFeatureReader(manifest, fixture_binding=cache.binding)

    def test_binary_fixture_cannot_bypass_production_binding(self):
        cache = self.create_cache()
        manifest = cache.path.relative_to(PROJECT_ROOT).as_posix()
        with self.assertRaises(ValueError):
            FrozenFeatureReader(manifest)


    def test_linked_cache_state_files_are_rejected_before_any_io(self):
        cache = self.create_cache()
        manifest = cache.path.relative_to(PROJECT_ROOT).as_posix()
        root = cache.root.relative_to(PROJECT_ROOT).as_posix()
        filenames = ('.writer.lock', '.incremental-transaction.json', 'manifest.json',
                     'tables.json', 'index.sqlite3', 'features.data', 'analysis.data')
        readers = (
            lambda: load_manifest(manifest, verify=False, fixture_binding=cache.binding),
            lambda: load_item(manifest, 'binary_fixture:item', fixture_binding=cache.binding),
            lambda: FrozenFeatureReader(manifest, fixture_binding=cache.binding),
            lambda: V3FeatureCache(root, dataset_stage='pretrain', tables=TABLES, binding=cache.binding),
        )
        for name in filenames:
            flagged = cache.root / name
            for detector in ('is_symlink', 'is_junction'):
                with self.subTest(name=name, detector=detector):
                    with mock.patch.object(Path, detector, autospec=True,
                                           side_effect=lambda path: path == flagged):
                        with mock.patch('preprocessing.v3_cache.FileLock',
                                        side_effect=AssertionError('链接拒绝之前不能加锁或触发事务恢复')):
                            for read in readers:
                                with self.assertRaisesRegex(ValueError, '链接|junction'):
                                    read()

    def test_internal_manifest_parser_rejects_links_before_reading(self):
        from preprocessing.v3_cache import _read_manifest_file
        cache = self.create_cache()
        for detector in ('is_symlink', 'is_junction'):
            with self.subTest(detector=detector):
                with mock.patch.object(Path, detector, autospec=True,
                                       side_effect=lambda path: path == cache.path):
                    with mock.patch.object(Path, 'read_bytes',
                                           side_effect=AssertionError('链接清单不得读取')):
                        with self.assertRaisesRegex(ValueError, '链接|junction'):
                            _read_manifest_file(cache.path)


class BinaryStageWiringTests(unittest.TestCase):
    """通过真实 configure_stage、CLI 与 runner 参数解析验证接线，替换训练器本体。"""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix='test_binary_stage_', dir='test')
        self.addCleanup(temporary.cleanup)
        self.folder = Path(temporary.name).resolve().relative_to(PROJECT_ROOT)

    def dataset_config(self, *, base='data/binary', omit_base=False, task='variance'):
        document = {'schema_version': 3}
        if not omit_base:
            document['binary_data_dir'] = base
        path = self.folder / 'dataset.yaml'
        path.write_text(yaml.safe_dump(document), encoding='utf-8')
        config = Config(task=task)
        config.dataset_config = path.as_posix()
        return config

    def test_default_cache_follows_binary_dir_in_both_stage_directions(self):
        for task in ('variance', 'acoustic'):
            for initial in ('artifacts/data', 'artifacts/data/pretrain', 'artifacts/data/finetune',
                            'data/binary', 'data/binary/pretrain', 'data/binary/finetune'):
                config = self.dataset_config(task=task)
                config.training.prepared_dir = initial
                for stage in ('finetune', 'pretrain', 'finetune'):
                    with self.subTest(task=task, initial=initial, stage=stage):
                        self.assertIs(configure_stage(config, stage), config)
                        self.assertEqual(config.training.prepared_dir, f'data/binary/{stage}')
                        self.assertEqual(config_from_dict(config.to_dict()).to_dict(), config.to_dict())

    def test_missing_binary_dir_keeps_legacy_artifact_stage_defaults(self):
        config = self.dataset_config(omit_base=True)
        for stage in ('pretrain', 'finetune', 'pretrain'):
            configure_stage(config, stage)
            self.assertEqual(config.training.prepared_dir, f'artifacts/data/{stage}')

    def test_explicit_custom_prepared_paths_keep_priority(self):
        for explicit in ('artifacts/custom_cache', 'artifacts/data/manual',
                         'data/binary/pretrain/manual', 'data/binary/finetune/手动缓存'):
            config = self.dataset_config()
            config.training.prepared_dir = explicit
            for stage in ('pretrain', 'finetune'):
                with self.subTest(explicit=explicit, stage=stage):
                    configure_stage(config, stage)
                    self.assertEqual(config.training.prepared_dir, explicit)

    def test_invalid_dataset_binary_dir_is_rejected_before_stage_mutation(self):
        for base in ('data/full_label', 'data/no_label', 'data/other', '../v3/artifacts/cache',
                     'data/binary/pretrain/../finetune', '', 3):
            config = self.dataset_config(base=base)
            before = config.to_dict()
            with self.subTest(base=base), self.assertRaises(ValueError):
                configure_stage(config, 'finetune')
            self.assertEqual(config.to_dict(), before)

    def test_current_binarize_cli_selects_dataset_stage_cache(self):
        from preprocessing.pipeline import main as binarize_main
        for stage in ('pretrain', 'finetune'):
            command = ['--stage', stage]
            if stage == 'finetune':
                command += ['--tables-dir', 'artifacts/explicit_parent']
            with self.subTest(stage=stage), contextlib.redirect_stdout(io.StringIO()):
                # 仅替换耗时特征准备；真实 argparse 和输出目录选择必须完整通过。
                with mock.patch('preprocessing.pipeline.prepare_registered', return_value={}) as prepare:
                    binarize_main(command)
                self.assertEqual(prepare.call_args.kwargs['output_dir'], f'data/binary/{stage}')
                self.assertNotIn('channel_policy', prepare.call_args.kwargs['preprocessing_overrides'])

    def test_binarize_cli_channel_policy_is_explicit_and_validated(self):
        from preprocessing.pipeline import main as binarize_main
        for policy in ('mean', 'reject'):
            with self.subTest(policy=policy), contextlib.redirect_stdout(io.StringIO()):
                with mock.patch('preprocessing.pipeline.prepare_registered', return_value={}) as prepare:
                    binarize_main(['--stage', 'pretrain', '--channel-policy', policy])
                self.assertEqual(prepare.call_args.kwargs['preprocessing_overrides']['channel_policy'], policy)
        with contextlib.redirect_stderr(io.StringIO()):
            with mock.patch('preprocessing.pipeline.prepare_registered') as prepare:
                with self.assertRaises(SystemExit) as error:
                    binarize_main(['--stage', 'pretrain', '--channel-policy', 'first'])
                self.assertEqual(error.exception.code, 2)
                prepare.assert_not_called()

    def test_current_training_cli_selects_dataset_stage_cache(self):
        from scripts import train
        for task in ('variance', 'acoustic'):
            for stage in ('pretrain', 'finetune'):
                with self.subTest(task=task, stage=stage), contextlib.redirect_stdout(io.StringIO()):
                    # 真实 CLI、configure_stage 和 runner 参数解析执行；不构造 CUDA 训练器。
                    with mock.patch('training.runner.Trainer') as trainer:
                        trainer.return_value.run.return_value = {}
                        train.main(['--config', f'configs/{task}.yaml', '--stage', stage])
                    expected = f'data/binary/{stage}'
                    config, manifest = trainer.call_args.args
                    self.assertEqual(config.training.prepared_dir, expected)
                    self.assertEqual(manifest, expected + '/manifest.json')
                    self.assertEqual(config.model.hidden_size, load_config().model.hidden_size)

    def test_training_cli_explicit_manifest_keeps_priority(self):
        from scripts import train
        for stage in ('pretrain', 'finetune'):
            with self.subTest(stage=stage), contextlib.redirect_stdout(io.StringIO()):
                with mock.patch('training.runner.Trainer') as trainer:
                    trainer.return_value.run.return_value = {}
                    train.main(['--config', 'configs/variance.yaml', '--stage', stage,
                                '--manifest', 'artifacts/explicit_manifest/manifest.json'])
                self.assertEqual(trainer.call_args.args[1], 'artifacts/explicit_manifest/manifest.json')

    def test_training_cli_explicit_prepared_overlay_keeps_priority(self):
        from scripts import train
        for stage in ('pretrain', 'finetune'):
            for base in ('artifacts/manual_cache', f'data/binary/{stage}/manual_cache'):
                overlay = self.folder / 'prepared.yaml'
                overlay.write_text(yaml.safe_dump({'schema_version': 3,
                                                  'training': {'prepared_dir': base}}), encoding='utf-8')
                with self.subTest(stage=stage, base=base), contextlib.redirect_stdout(io.StringIO()):
                    with mock.patch('training.runner.Trainer') as trainer:
                        trainer.return_value.run.return_value = {}
                        train.main(['--config', 'configs/variance.yaml', '--stage', stage,
                                    '--overlay', overlay.as_posix()])
                    self.assertEqual(trainer.call_args.args[0].training.prepared_dir, base)
                    self.assertEqual(trainer.call_args.args[1], base + '/manifest.json')


if __name__ == '__main__':
    unittest.main(verbosity=2)
