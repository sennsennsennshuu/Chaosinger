"""扫描注册须显式身份、阶段和质量；预览/失败不能改原始数据或配置。"""
from __future__ import annotations

from pathlib import Path
import contextlib
import io
import tempfile
import unittest
from unittest import mock

import yaml

from scripts.register_datasets import register_datasets
from preprocessing.dataset_registry import scan_registry


class RegistrationCliTests(unittest.TestCase):
    def setUp(self):
        parent = Path('artifacts/test_registration')
        parent.mkdir(parents=True, exist_ok=True)
        temporary = tempfile.TemporaryDirectory(dir=parent)
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve().relative_to(Path.cwd())
        self.full, self.unlabelled = self.root/'full_label', self.root/'no_label'
        self.full.mkdir(parents=True)
        self.unlabelled.mkdir()
        for name in ('one', 'two'):
            (self.unlabelled/name).mkdir()
        self.config = self.root/'dataset.yaml'
        self.config.write_text(yaml.safe_dump({'schema_version': 3, 'test_only': True,
            'data_roots': {'full_label': self.full.as_posix(), 'auto_vocal2midi2': self.unlabelled.as_posix()},
            'quality_tiers': {'pretrain': ['high', 'standard'], 'finetune': ['high', 'standard']},
            'datasets': [], 'auto_labeling': {}, 'registration_templates': {}}, sort_keys=False), encoding='utf-8')

    def register(self, **kwargs):
        return register_datasets(self.config.as_posix(), label_mode='auto_vocal2midi2',
                                 speaker_template='source:{dataset_name}', language='zh', **kwargs)

    def test_preview_and_atomic_apply_of_all_discovered_sources(self):
        original = self.config.read_bytes()
        preview = self.register()
        self.assertEqual(preview['added_count'], 2)
        self.assertFalse(preview['applied'])
        self.assertEqual(self.config.read_bytes(), original)
        done = self.register(apply=True)
        self.assertTrue(done['applied'])
        persisted = yaml.safe_load(self.config.read_text(encoding='utf-8'))
        self.assertNotIn('_phoneme_policy', persisted)
        self.assertFalse(any(key.startswith('_') for key in persisted))
        registry = scan_registry(self.config.as_posix())
        self.assertEqual(registry['registered_count'], 2)
        self.assertEqual({row['speaker'] for row in registry['datasets']}, {'source:one', 'source:two'})
        self.assertEqual(self.register(apply=True)['added_count'], 0)

    def test_standard_quality_cannot_be_registered_for_finetune(self):
        original = self.config.read_bytes()
        with self.assertRaisesRegex(ValueError, 'full_label'):
            self.register(stages=['finetune'], quality_tier='standard', apply=True)
        self.assertEqual(self.config.read_bytes(), original)

    def test_explicit_name_does_not_register_other_dataset(self):
        self.register(dataset_names=['one'], stages=['pretrain'], quality_tier='standard', apply=True)
        registry = scan_registry(self.config.as_posix())
        self.assertEqual(registry['registered_count'], 1)
        self.assertEqual(registry['datasets'][0]['dataset_name'], 'one')
        self.assertEqual([p['dataset_name'] for p in registry['pending_registration']], ['two'])

    def test_label_mode_defaults_apply_to_api_and_cli(self):
        """真实 CLI 解析后预览/落盘，同步覆盖 full 与 auto 两条轨道默认值。"""
        from scripts.register_datasets import main
        (self.full / 'labelled').mkdir()
        with contextlib.redirect_stdout(io.StringIO()):
            result = main(['--config', self.config.as_posix(), '--label-mode', 'full_label',
                           '--speaker', 'explicit_full', '--language', 'ja', '--apply'])
        self.assertEqual(result['added'][0]['stages'], ['pretrain', 'finetune'])
        self.assertEqual(result['added'][0]['quality_tier'], 'standard')
        auto = self.register(apply=True)
        self.assertTrue(all(row['stages'] == ['pretrain'] and row['quality_tier'] == 'standard'
                            for row in auto['added']))
        with contextlib.redirect_stdout(io.StringIO()), mock.patch(
                'scripts.register_datasets.register_datasets', return_value={}) as register:
            main(['--config', self.config.as_posix(), '--label-mode', 'auto_vocal2midi2',
                  '--speaker', 'explicit_auto', '--language', 'zh'])
        self.assertIsNone(register.call_args.kwargs['stages'])
        self.assertIsNone(register.call_args.kwargs['quality_tier'])

    def test_auto_high_quality_still_cannot_register_finetune(self):
        original = self.config.read_bytes()
        with self.assertRaisesRegex(ValueError, 'full_label'):
            self.register(stages=['pretrain', 'finetune'], quality_tier='high', apply=True)
        self.assertEqual(self.config.read_bytes(), original)
        self.assertFalse(list(self.root.glob('.dataset.*.yaml')))

    def test_full_label_explicit_pretrain_standard_remains_allowed(self):
        (self.full / 'labelled').mkdir()
        result = register_datasets(self.config.as_posix(), label_mode='full_label',
            speaker='explicit_full', language='ja', stages=['pretrain'], quality_tier='standard', apply=True)
        self.assertEqual(result['added'][0]['stages'], ['pretrain'])
        self.assertEqual(result['added'][0]['quality_tier'], 'standard')

    def test_public_no_label_accepts_prelabeled_language_and_rejects_mixed_batch(self):
        """手册命令必须真实走到写入；同批另有不支持 ASR 的纯音频目录时整批拒绝。"""
        from scripts.register_datasets import main
        raw = self.unlabelled / 'one' / 'raw'
        (raw / 'wavs').mkdir(parents=True)
        (raw / 'transcriptions.csv').write_text('name,ph_seq\n', encoding='utf-8')
        args = ['--config', self.config.as_posix(), '--label-mode', 'no_label',
                '--speaker', 'singer', '--language', 'ko', '--apply']
        original = self.config.read_bytes()
        with self.assertRaisesRegex(ValueError, '自动标注不支持'):
            main(args)
        self.assertEqual(self.config.read_bytes(), original)
        with contextlib.redirect_stdout(io.StringIO()):
            main(args + ['--dataset-name', 'one'])
        entry = scan_registry(self.config.as_posix())['datasets'][0]
        self.assertEqual((entry['language'], entry['stages'], entry['label_mode']),
                         ('ko', ['pretrain'], 'auto_vocal2midi2'))

    def test_registration_language_follows_configured_dictionaries(self):
        """完整标注可使用词典已声明的闽南语；未声明语种不得写入注册表。"""
        (self.full / 'song').mkdir()
        args = dict(config_path=self.config.as_posix(), label_mode='full_label',
                    speaker='singer', apply=True)
        original = self.config.read_bytes()
        with self.assertRaisesRegex(ValueError, 'language'):
            register_datasets(language='unknown', **args)
        self.assertEqual(self.config.read_bytes(), original)
        register_datasets(language='nan', **args)
        self.assertEqual(scan_registry(self.config.as_posix())['datasets'][0]['language'], 'nan')

    def test_sidecar_accepts_public_alias_but_rejects_wrong_root(self):
        path = self.unlabelled / 'one' / 'dataset.yaml'
        row = dict(dataset_name='one', label_mode='no_label', speaker='singer', language='zh')
        path.write_text(yaml.safe_dump(row), encoding='utf-8')
        entry = scan_registry(self.config.as_posix())['datasets'][0]
        self.assertEqual(entry['stages'], ['pretrain'])
        row['label_mode'] = 'full_label'
        path.write_text(yaml.safe_dump(row), encoding='utf-8')
        with self.assertRaisesRegex(ValueError, '扫描根'):
            scan_registry(self.config.as_posix())

    def test_language_and_identity_are_never_guessed(self):
        with self.assertRaisesRegex(ValueError, 'language'):
            register_datasets(self.config.as_posix(), label_mode='auto_vocal2midi2', speaker='test')
        with self.assertRaisesRegex(ValueError, 'speaker'):
            register_datasets(self.config.as_posix(), label_mode='auto_vocal2midi2', language='zh')
        with self.assertRaises(ValueError):
            self.register(dataset_names=['not-found'], apply=True)


if __name__ == '__main__':
    unittest.main()
