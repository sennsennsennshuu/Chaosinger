"""扫描注册须显式身份、阶段和质量；预览/失败不能改原始数据或配置。"""
from __future__ import annotations

from pathlib import Path
import unittest
from uuid import uuid4

import yaml

from scripts.register_datasets import register_datasets
from preprocessing.dataset_registry import scan_registry


class RegistrationCliTests(unittest.TestCase):
    def setUp(self):
        self.root = Path('artifacts/test_registration')/uuid4().hex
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
            self.register(stages=['finetune'], apply=True)
        self.assertEqual(self.config.read_bytes(), original)

    def test_explicit_name_does_not_register_other_dataset(self):
        self.register(dataset_names=['one'], stages=['pretrain'], quality_tier='standard', apply=True)
        registry = scan_registry(self.config.as_posix())
        self.assertEqual(registry['registered_count'], 1)
        self.assertEqual(registry['datasets'][0]['dataset_name'], 'one')
        self.assertEqual([p['dataset_name'] for p in registry['pending_registration']], ['two'])

    def test_language_and_identity_are_never_guessed(self):
        with self.assertRaisesRegex(ValueError, 'language'):
            register_datasets(self.config.as_posix(), label_mode='auto_vocal2midi2', speaker='test')
        with self.assertRaisesRegex(ValueError, 'speaker'):
            register_datasets(self.config.as_posix(), label_mode='auto_vocal2midi2', language='zh')
        with self.assertRaises(ValueError):
            self.register(dataset_names=['not-found'], apply=True)


if __name__ == '__main__':
    unittest.main()
