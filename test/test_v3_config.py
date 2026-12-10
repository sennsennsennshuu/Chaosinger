"""v3 配置专项门禁：严格版本、正式结构、路径隔离及跨平台 overlay。

临时 YAML 只放在 artifacts/v3_gates/config_optimizer 下，并在测试结束后清理。
测试仅读取已有数据源配置，不读取/修改原始录音，不访问云端。
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import fields
from pathlib import Path
import json
import tempfile
import unittest
from unittest.mock import patch

import yaml

from basics.config import (
    PROJECT_ROOT, AnalysisConfig, Config, ModelConfig, artifact_path,
    config_fingerprint, config_from_dict, load_config, project_path,
)


class V3ConfigTests(unittest.TestCase):
    """所有正式入口共用同一严格 schema，不用测试专用宽松加载器。"""

    @classmethod
    def setUpClass(cls):
        root = Path('artifacts/v3_gates/config_optimizer')
        root.mkdir(parents=True, exist_ok=True)
        cls.temporary = tempfile.TemporaryDirectory(prefix='test_config_', dir=root)
        cls.directory = Path(cls.temporary.name).resolve().relative_to(PROJECT_ROOT)

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def write_yaml(self, name, text):
        path = self.directory / name
        path.write_text(text, encoding='utf-8')
        return path.as_posix()

    def test_formal_model_architectures_and_learning_rates(self):
        expected = {
            'base': (768, 12, 8, 4, 12, 8, 8.e-5),
            'variance': (768, 12, 8, 4, 12, 8, 8.e-5),
            'acoustic': (768, 12, 8, 4, 12, 8, 8.e-5),
        }
        for name, values in expected.items():
            with self.subTest(name=name):
                config = load_config(f'configs/{name}.yaml')
                model, training = config.model, config.training
                self.assertEqual((model.hidden_size, model.num_heads, model.encoder_layers,
                                  model.state_layers, model.phonator_layers, model.flow_layers,
                                  training.learning_rate), values)
                self.assertEqual((config.schema_version, model.ffn_multiplier, model.flow_steps), (3, 4, 8))
                self.assertEqual(model.drop_path_rate, .1)
                self.assertEqual(training.warmup_steps, 4000)
                self.assertEqual((training.lr_slow_start_steps, training.lr_slow_start_reference_steps,
                                  training.lr_decay_steps, training.lr_decay_gamma), (20000, 100000, 5000, .8))
                self.assertEqual((training.permanent_ckpt_start, training.permanent_ckpt_interval,
                                  training.keep_checkpoints), (10000, 10000, 5))
                self.assertTrue(model.gradient_checkpointing)

    def test_waveform_endpoint_and_measured_analysis_contract(self):
        config = load_config('configs/acoustic.yaml')
        self.assertEqual(config.model.source_filter_revision, 3)
        self.assertEqual(config.model.source_filter_residual_limit, .25)
        self.assertEqual(config.loss.waveform_gradient_mode, 'coupled')
        self.assertEqual(config.loss.waveform_start_step, 0)
        self.assertEqual(config.loss.flow_endpoint_start_step, 0)
        self.assertEqual((config.loss.waveform_warmup_steps, config.loss.flow_endpoint_warmup_steps), (2000, 6000))
        self.assertEqual(config.loss.waveform_stft_sizes, [256, 512, 1024, 2048, 4096])
        self.assertEqual((config.loss.harmonic_frequency_min_hz, config.loss.harmonic_frequency_max_hz), (2000., 10000.))
        self.assertEqual((config.analysis.observation_dim, config.analysis.supervised_observation_dim), (119, 117))
        self.assertEqual((config.training.waveform_min_seconds, config.training.waveform_max_seconds), (.5, 1.))
        for name in ('waveform', 'waveform_stft', 'waveform_macro', 'waveform_macro_difference',
                     'macro_envelope', 'macro_difference', 'inter_harmonic_valley', 'glottal_modulation', 'flow_endpoint'):
            self.assertGreater(getattr(config.loss, name), 0, name)
        metadata = json.loads(Path(config.analysis.analyzer_metadata).read_text(encoding='utf-8-sig'))
        self.assertEqual(metadata['outputs']['observations']['shape'][-1], config.analysis.observation_dim)
        self.assertEqual(sum(metadata['observations']['available']), config.analysis.supervised_observation_dim)
        self.assertEqual(sum(count > 0 for count in metadata['observations']['label_counts']), 117)
        self.assertEqual([index for index, available in enumerate(metadata['observations']['available']) if not available], [3, 4])

    def test_no_removed_control_or_migration_fields(self):
        removed = {
            'registration', 'registration_control_revision', 'registration_logits',
            'breath_support', 'vocal_effort', 'adduction', 'breathiness', 'vocal_weight',
            'vowel_openness', 'resonance_brightness', 'twang', 'nasality', 'legato',
            'proxy_direction', 'legacy_prior', 'variance_carrier_branch_revision',
        }
        config = load_config()
        def check(value):
            if isinstance(value, dict):
                self.assertFalse(set(value) & removed)
                for item in value.values():
                    check(item)
            elif isinstance(value, list):
                for item in value:
                    check(item)
        check(config.to_dict())
        for section in ('model', 'loss', 'training'):
            for name in removed:
                with self.subTest(section=section, name=name), self.assertRaises(ValueError):
                    config_from_dict({'schema_version': 3, section: {name: 0}})

    def test_refuses_v2_and_missing_or_coerced_schema(self):
        for values in ({}, {'schema_version': 2}, {'schema_version': '3'},
                       {'schema_version': 3.}, {'schema_version': True}):
            with self.subTest(values=values), self.assertRaises(ValueError):
                config_from_dict(values)

    def test_v2_parent_cannot_be_overridden_to_v3(self):
        old = self.write_yaml('old.yaml', 'schema_version: 2\n')
        new = self.write_yaml('new.yaml', f'base_config: [{old}]\nschema_version: 3\n')
        with self.assertRaisesRegex(ValueError, '拒绝 v2'):
            load_config(new)

    def test_unknown_keys_rejected_in_every_section(self):
        for section in ('model', 'loss', 'training', 'analysis', 'audio', 'data'):
            with self.subTest(section=section), self.assertRaisesRegex(ValueError, '未知'):
                config_from_dict({'schema_version': 3, section: {'not_a_real_field': 1}})
        with self.assertRaises(ValueError):
            config_from_dict({'schema_version': 3, 'not_a_real_section': 1})

    def test_duplicate_yaml_keys_and_merge_keys_rejected(self):
        texts = ('schema_version: 3\nschema_version: 3\n',
                 'schema_version: 3\nmodel:\n  hidden_size: 512\n  hidden_size: 768\n',
                 'schema_version: 3\nmodel:\n  <<: {hidden_size: 512}\n')
        for index, text in enumerate(texts):
            with self.subTest(index=index), self.assertRaises(ValueError):
                load_config(self.write_yaml(f'duplicate_{index}.yaml', text))

    def test_same_file_alias_collisions_rejected(self):
        values = [
            {'hidden_size': 512, 'model': {'hidden_size': 512}},
            {'optimizer_args': {'lr': 1.2e-4}, 'training': {'learning_rate': 1.2e-4}},
        ]
        for valueset in values:
            with self.subTest(values=valueset), self.assertRaisesRegex(ValueError, '碰撞'):
                config_from_dict({'schema_version': 3, **valueset})

    def test_cycles_and_duplicate_parent_paths_rejected(self):
        first = self.directory / 'first.yaml'
        second = self.directory / 'second.yaml'
        first.write_text(f'base_config: [{second.as_posix()}]\nschema_version: 3\n', encoding='utf-8')
        second.write_text(f'base_config: [{first.as_posix()}]\n', encoding='utf-8')
        with self.assertRaisesRegex(ValueError, '循环'):
            load_config(first)
        repeated = self.write_yaml('repeat.yaml', 'base_config: [configs/base.yaml, configs/./base.yaml]\n')
        with self.assertRaisesRegex(ValueError, '重复'):
            load_config(repeated)
        with self.assertRaises(ValueError):
            load_config(self.write_yaml('anchor.yaml', 'schema_version: 3\nmodel: &loop {unused: *loop}\n'))

    def test_overlay_preserves_task_width_lr_and_retention(self):
        for name in ('variance', 'acoustic'):
            self.assertFalse(Path('configs/local.yaml').exists())
            base = load_config(f'configs/{name}.yaml')
            cloud = load_config(f'configs/{name}.yaml', overlays=['configs/cloud.yaml'])
            with self.subTest(name=name):
                self.assertEqual(base.model, cloud.model)
                self.assertEqual(base.task, cloud.task)
                self.assertEqual(base.training.learning_rate, cloud.training.learning_rate)
                self.assertEqual(base.training.output_dir, cloud.training.output_dir)
                self.assertEqual(cloud.dataset_config, 'configs/dataset.yaml')
                self.assertEqual(cloud.training.devices, 'auto')
                self.assertEqual(cloud.training.validation_device, 'cuda')
                self.assertEqual(cloud.training.teacher_device, 'cuda')
        with self.assertRaises(ValueError):
            load_config(overlays=['configs/cloud.yaml', 'configs/./cloud.yaml'])
        with self.assertRaises(ValueError):
            load_config(overlays='configs/cloud.yaml')

    def test_data_sources_preserve_original_rules_as_readonly_inputs(self):
        from preprocessing.dataset_config import _normalize
        from preprocessing.dataset_registry import (
            IDENTITY_FIELDS, _read_config, _registration_entry, select_registered,
            validate_sample_identity,
        )

        # 使用正式转换入口解析别名和默认值；不扫描原音，也不创建或改写输入文件。
        path = Path('configs/dataset.yaml')
        original = path.read_bytes()
        readonly = AssertionError('数据来源配置归一化不得写入文件或创建目录')
        with patch.object(Path, 'write_text', side_effect=readonly), \
                patch.object(Path, 'write_bytes', side_effect=readonly), \
                patch.object(Path, 'mkdir', side_effect=readonly):
            current, _ = _read_config(path)
            declared = deepcopy(current['datasets'])
            resolved = [_registration_entry(row, current.get('registration_templates', {}),
                                            current['data_roots']) for row in declared]
            sources = [_normalize({key: value for key, value in row.items()
                                   if key not in IDENTITY_FIELDS}) for row in resolved]
            automatic = _registration_entry(
                {'raw_data_dir': 'data/no_label/alias_probe', 'label_mode': 'no_label',
                 'speaker': 'alias_probe', 'spk_id': 18, 'language': 'zh'},
                {}, current['data_roots'])

        self.assertEqual(current['schema_version'], 3)
        self.assertEqual(current['data_roots'],
                         {'full_label': 'data/full_label', 'auto_vocal2midi2': 'data/no_label'})
        # 固定用户显式指定的19条身份/语言关系，不能由目录名猜测或恢复旧18条模板。
        expected = {
            'opencpop/raw': ('opencpop', 0, 'zh'),
            'Myun_mellow/raw': ('Myun_mellow', 1, 'zh'),
            'Myun_normal/raw': ('Myun_normal', 2, 'ja'),
            'Myun_soft/raw': ('Myun_soft', 3, 'ja'),
            'Myun_power/raw': ('Myun_power', 4, 'ja'),
            'bgy/raw': ('Myun_normal', 2, 'ja'),
            'extraction/向安怡/raw': ('XiangAnyi', 5, 'zh'),
            'itako/raw': ('itako', 6, 'ja'),
            'karasu/raw': ('karasu', 7, 'ja'),
            'kiritan/raw': ('kiritan', 8, 'ja'),
            'PJS/raw': ('PJS', 9, 'ja'),
            'Amaboshi_CipherDB2/raw': ('Amaboshi_CipherDB2', 10, 'ja'),
            'ONIKU_KURUMI_UTAGOE_DB/raw': ('ONIKU_KURUMI', 11, 'ja'),
            'Project-AIdol-Public-English-Dataset-latest/raw': ('Project-AIdol', 12, 'en'),
            'Gtsingers/Chinese': ('Gtsingers_zh', 13, 'zh'),
            'Gtsingers/English': ('Gtsingers_en', 14, 'en'),
            'Gtsingers/Japanese': ('Gtsingers_ja', 15, 'ja'),
            'std/zh/raw': ('std_zh', 16, 'zh'),
            'std/ja/raw': ('std_ja', 17, 'ja'),
            'ppopCS/raw': ('ppopCS', 18, 'zh'),
            'CSD/english/raw': ('CSD_en', 19, 'en'),
            'CSD/korean/raw': ('CSD_ko', 20, 'ko'),
            'ACV-001/tw/raw': ('ACV001_tw', 21, 'nan'),
        }
        self.assertEqual(len(resolved), 23)
        self.assertEqual(len({row['name'] for row in resolved}), 23)
        self.assertEqual(
            {row['raw_data_dir']: (row['speaker'], row['spk_id'], row['language'])
             for row in current['datasets']},
            {'data/full_label/' + name: rule for name, rule in expected.items()})
        for raw, row, source in zip(current['datasets'], resolved, sources):
            with self.subTest(source=row['name']):
                self.assertEqual((row['label_mode'], row['stages'], row['quality_tier']),
                                 ('full_label', ['pretrain', 'finetune'], 'standard'))
                for field in ('speaker', 'spk_id', 'language'):
                    self.assertEqual(source[field], raw[field])
                self.assertEqual(source['test_prefixes'], raw.get('test_prefixes', []))
                # 转录表和音频仍归属同一原始目录，不能另选CSV或重定位时轴输入。
                for field, suffix in (('transcriptions', 'transcriptions.csv'), ('audio_dir', 'wavs')):
                    self.assertEqual((Path(source['root']) / source[field]).as_posix(),
                                     (Path(raw['raw_data_dir']) / suffix).as_posix())

        policy = current['_phoneme_policy']
        self.assertEqual(set(policy['dictionaries']), {'zh', 'ja', 'en', 'ko', 'nan'})
        self.assertEqual(policy['global_phonemes'], ['AP', 'EP', 'GS', 'SP', 'VF'])
        self.assertEqual(len(policy['merged_phoneme_groups']), 4)
        self.assertEqual({frozenset(group) for group in policy['merged_phoneme_groups']},
                         {frozenset(group) for group in (
                             ('zh:i', 'ja:i', 'en:iy', 'nan:i'), ('zh:ai', 'en:ay'),
                             ('zh:s', 'ja:s', 'en:s', 'nan:s'), ('zh:m', 'ja:m', 'en:m', 'nan:m'))})
        self.assertEqual(current['quality_tiers'],
                         {'pretrain': ['high', 'standard'], 'finetune': ['high', 'standard']})
        self.assertEqual(current['stage_label_modes'],
                         {'pretrain': ['full_label', 'auto_vocal2midi2'], 'finetune': ['full_label']})
        # no_label仅是自动标注别名；默认只供预训练，精调仍必须拒绝该轨道。
        self.assertEqual((automatic['label_mode'], automatic['stages'], automatic['quality_tier']),
                         ('auto_vocal2midi2', ['pretrain'], 'standard'))
        registry = {**current, 'datasets': [*resolved, automatic]}
        for stage, expected_rows in (('pretrain', [*resolved, automatic]), ('finetune', resolved)):
            self.assertEqual(select_registered(registry, stage=stage), expected_rows)
        with self.assertRaisesRegex(ValueError, 'full_label'):
            validate_sample_identity({**automatic, 'stages': ['pretrain', 'finetune']})
        self.assertEqual(current['datasets'], declared)
        self.assertNotIn('../v2', json.dumps(current, ensure_ascii=False))
        self.assertEqual(path.read_bytes(), original)

    def test_only_single_formal_model_config_family_exists(self):
        allowed = {'base.yaml', 'variance.yaml', 'acoustic.yaml', 'dataset.yaml', 'cloud.yaml'}
        actual = {path.name for path in Path('configs').glob('*.yaml')}
        self.assertTrue(actual <= allowed, actual - allowed)
        self.assertFalse(Path('configs/variance_xl.yaml').exists())
        self.assertFalse(Path('configs/acoustic_xl.yaml').exists())

    def test_all_writable_paths_stay_in_artifacts(self):
        for field in ('output_dir', 'prepared_dir', 'init_checkpoint', 'variance_checkpoint'):
            for path in ('../v2/checkpoints/fail', 'checkpoints/fail', 'artifacts/../../v2/fail'):
                with self.subTest(field=field, path=path), self.assertRaises(ValueError):
                    config_from_dict({'schema_version': 3, 'training': {field: path}})
        self.assertEqual(artifact_path('artifacts/v3_gates'), PROJECT_ROOT / 'artifacts/v3_gates')
        self.assertEqual(project_path('../v2/data').name, 'data')
        self.assertEqual(project_path('../v2/data').parent.name, 'v2')

    def test_windows_and_posix_absolute_paths_rejected_on_any_host(self):
        for path in ('C:/outside', 'C:\\outside', '/tmp/outside', '\\\\host\\share\\outside', '\\outside'):
            with self.subTest(path=path), self.assertRaises(ValueError):
                project_path(path)
        with self.assertRaises(ValueError):
            load_config('../v2/configs/base.yaml')

    def test_cross_platform_cache_filenames_reject_path_injection(self):
        for filename in ('../fail', '..\\fail', 'C:fail', '.', '..'):
            for section, name in (('analysis', 'filename'), ('training', 'acoustic_cache_filename')):
                with self.subTest(filename=filename, section=section), self.assertRaises(ValueError):
                    config_from_dict({'schema_version': 3, section: {name: filename}})

    def test_scalar_types_nan_and_hard_contracts_rejected(self):
        changes = [
            {'model': {'hidden_size': True}}, {'model': {'hidden_size': 256}},
            {'model': {'hidden_size': 512}}, {'model': {'ffn_multiplier': 2}},
            {'model': {'num_heads': 8}}, {'model': {'encoder_layers': 6}},
            {'audio': {'sample_rate': '44100'}},
            {'audio': {'sample_rate': True}}, {'audio': {'fmin': False}},
            {'model': {'drop_path_rate': 1.}}, {'model': {'source_filter_revision': 2}},
            {'model': {'flow_steps': 1}}, {'loss': {'waveform_gradient_mode': 'source_only'}},
            {'analysis': {'observation_dim': 117}}, {'training': {'learning_rate': float('nan')}},
            {'training': {'muon_args': {'momentum': float('inf')}}},
            {'training': {'warmup_steps': True}}, {'loss': {'flow_endpoint': -1.}},
            {'loss': {'waveform_stft_sizes': [256, 512, 1024]}},
            {'training': {'lr_scheduler': 'warmup_cosine'}},
            {'training': {'waveform_min_seconds': .1}},
        ]
        for change in changes:
            with self.subTest(change=change), self.assertRaises(ValueError):
                config_from_dict({'schema_version': 3, **change})

    def test_optimizer_hyperparameters_validated_before_construction(self):
        for arguments in ({'lr': .01}, {'momentum': True}, {'ns_steps': 0}, {'nesterov': 1}):
            with self.subTest(arguments=arguments), self.assertRaises(ValueError):
                config_from_dict({'schema_version': 3, 'training': {'muon_args': arguments}})
        for arguments in ({'betas': [True, .9]}, {'betas': [.9, 1.]}, {'eps': 0.},
                          {'foreach': True, 'fused': True}, {'capturable': True}):
            with self.subTest(arguments=arguments), self.assertRaises(ValueError):
                config_from_dict({'schema_version': 3, 'training': {'adamw_args': arguments}})

    def test_complete_roundtrip_and_independent_mutable_defaults(self):
        first = load_config('configs/acoustic.yaml')
        dictionary = first.to_dict()
        restored = config_from_dict(dictionary)
        self.assertEqual(first, restored)
        self.assertEqual(config_fingerprint(first), config_fingerprint(restored))
        dictionary['loss']['waveform_stft_sizes'].append(8192)
        dictionary['training']['muon_args']['ns_steps'] = 1
        self.assertEqual(first.loss.waveform_stft_sizes, [256, 512, 1024, 2048, 4096])
        self.assertEqual(first.training.muon_args['ns_steps'], 5)
        self.assertEqual(Config().schema_version, 3)
        self.assertEqual(AnalysisConfig().observation_dim, 119)
        self.assertIn('drop_path_rate', {item.name for item in fields(ModelConfig)})

    def test_loading_does_not_create_directories_or_change_training_length(self):
        with patch.object(Path, 'mkdir', side_effect=AssertionError('配置加载不得创建目录')):
            config = load_config()
        # 仅跑很少更新的工程门禁也能使用正式固定 warmup，不必伪造另一份 LR 日程。
        values = config.to_dict()
        values['training']['max_steps'] = 2
        bounded = config_from_dict(values)
        self.assertEqual(bounded.training.max_steps, 2)
        self.assertEqual(bounded.training.warmup_steps, 4000)


    def test_stage_helper_sets_independent_learning_schedules_and_task_directories(self):
        from training.transfer import configure_stage
        for task in ('variance','acoustic'):
            c=load_config('configs/'+task+'.yaml')
            self.assertIs(configure_stage(c,'pretrain'),c)
            self.assertEqual((c.task,c.training.dataset_stage,c.training.learning_rate,c.training.warmup_steps),
                             (task,'pretrain',8e-5,4000))
            configure_stage(c,'finetune',init_checkpoint='artifacts/parent/latest.json',target_speakers=['singer_b','singer_a'])
            self.assertEqual((c.task,c.training.dataset_stage,c.training.learning_rate,c.training.warmup_steps),
                             (task,'finetune',3e-5,500))
            self.assertEqual(c.training.output_dir,'artifacts/checkpoints/'+task+'/finetune')
            self.assertEqual(c.training.target_speakers,['singer_a','singer_b'])
            self.assertEqual(config_from_dict(c.to_dict()).to_dict(),c.to_dict())

    def test_invalid_stage_initialization_and_speaker_options_rejected(self):
        from training.transfer import configure_stage
        cases=[('pretrain',{'init_checkpoint':'artifacts/parent.pt'}),
               ('finetune',{'target_speakers':'one_singer'}),
               ('finetune',{'target_speakers':['same','same']}),('acoustic',{})]
        for stage,options in cases:
            with self.subTest(stage=stage,options=options),self.assertRaises(ValueError):
                configure_stage(load_config(),stage,**options)
        for values in ({'dataset_stage':'variance'},{'init_use_ema':'yes'},
                       {'finetune_learning_rate':0},{'finetune_warmup_steps':-1},
                       {'target_speakers':['singer']},{'teacher_device':'bogus'}):
            with self.subTest(values=values),self.assertRaises(ValueError):
                config_from_dict({'schema_version':3,'training':values})


if __name__ == '__main__':
    unittest.main(verbosity=2)
