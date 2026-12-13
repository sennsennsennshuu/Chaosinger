"""门禁回执必须绑定真实源码/模型，并明确拒绝只写passed或过期文件。"""
from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
import unittest
from unittest.mock import patch
from uuid import uuid4

from scripts import preflight
from utils.checkpoint import atomic_json, file_sha256


class PreflightTests(unittest.TestCase):
    def setUp(self):
        self.root = Path('artifacts/test_preflight')/uuid4().hex
        self.root.mkdir(parents=True)
        self.source = self.root/'producer.py'
        self.model = self.root/'model.bin'
        self.source.write_text('# 已核验的生产者\n', encoding='utf-8')
        self.model.write_bytes(b'fixed-model')
        self.receipt = self.root/'gate.json'

    def document(self):
        return {'schema_version': 3, 'passed': True, 'real_model_inference': True,
                'source_files': {self.source.as_posix(): file_sha256(self.source)},
                'model_files': {self.model.as_posix(): file_sha256(self.model)}}

    def test_bound_receipt_validates_and_source_change_invalidates(self):
        atomic_json(self.receipt, self.document())
        with patch.object(preflight, 'artifact_path', return_value=self.receipt.resolve()):
            self.assertTrue(preflight.collect_label_gate('rmvpe')['real_model_inference'])
            self.source.write_text('# 改变算法但没有重验\n', encoding='utf-8')
            with self.assertRaisesRegex(RuntimeError, '文件改变'):
                preflight.collect_label_gate('rmvpe')

    def test_model_change_invalidates_same_passed_receipt(self):
        atomic_json(self.receipt, self.document())
        self.model.write_bytes(b'new-model')
        with patch.object(preflight, 'artifact_path', return_value=self.receipt.resolve()):
            with self.assertRaisesRegex(RuntimeError, '模型文件改变'):
                preflight.collect_label_gate('rmvpe')

    def test_boolean_without_real_inference_or_binding_is_not_accepted(self):
        for key in ('real_model_inference', 'source_files', 'model_files'):
            with self.subTest(key=key):
                document = self.document()
                del document[key]
                atomic_json(self.receipt, document)
                with patch.object(preflight, 'artifact_path', return_value=self.receipt.resolve()):
                    with self.assertRaises(RuntimeError):
                        preflight.collect_label_gate('rmvpe')

    def test_finalize_requires_current_complete_suite(self):
        with patch.object(preflight, 'run_command') as run:
            with self.assertRaisesRegex(ValueError, '同一次'):
                preflight.main(['--finalize'])
            run.assert_not_called()

    def test_flash_formal_cuda_rejects_old_width_or_changed_source_receipt(self):
        """门禁不会仅因文件名为384就接受旧模型，也不能忽略回执绑定源码改变。"""
        config = vars(preflight.load_config('configs/acoustic.yaml').model)
        model = {'schema_version': 3, 'passed': True, 'model_config': {**config, 'hidden_size': 768},
                 'source_files': {self.source.as_posix(): file_sha256(self.source)}}
        coupled = {'schema_version': 3, 'passed': True, 'model_config': config,
                   'source_files': {self.source.as_posix(): file_sha256(self.source)}}
        with patch.object(preflight, 'read_json', side_effect=[model, coupled]):
            with self.assertRaisesRegex(RuntimeError, '384d'):
                preflight.collect_formal_cuda()
        model['model_config'] = config
        self.source.write_text('# 当前实现已改变\n', encoding='utf-8')
        with patch.object(preflight, 'read_json', side_effect=[model, coupled]):
            with self.assertRaisesRegex(RuntimeError, '文件改变'):
                preflight.collect_formal_cuda()

    def test_finalize_cannot_skip_new_D_E_behavior_gates(self):
        # 不把skipped或仅写摘要视作新合同验收；每个专项模块都必须有真成功项。
        document = {'successes': [
            'test.test_v3_oral_projection_d.ProjectionTests.test_geometry',
            'test.test_v3_phoneme_contract.PhonemeTests.test_global_token',
            'test.test_v3_vocabulary_integration.IntegrationTests.test_shared_rows',
            'test.test_v3_stereo_contract.ChannelTests.test_explicit_mean',
        ]}
        counts = preflight.require_incremental_tests(document)
        self.assertEqual(set(counts.values()), {1})
        document['successes'].pop()
        with self.assertRaisesRegex(RuntimeError, 'D/E专项门禁'):
            preflight.require_incremental_tests(document)

    def test_finalize_requires_actual_success_for_all_training_speed_modules(self):
        # 成功摘要必须来自实际执行；skip、删模块及只有 passed=True 都不作验收。
        names = ('runner', 'cache', 'blocks', 'acoustic', 'compile')
        document = {'successes': ['test.test_v3_speed_' + name + '.BehaviorTests.test_contract'
                                  for name in names]}
        self.assertEqual(preflight.require_training_speed_tests(document),
                         {name: 1 for name in names})
        for index in range(len(names)):
            missing = {'successes': document['successes'][:index] + document['successes'][index+1:]}
            with self.subTest(missing=names[index]), self.assertRaisesRegex(RuntimeError, '提速专项'):
                preflight.require_training_speed_tests(missing)
        with self.assertRaisesRegex(RuntimeError, '提速专项'):
            preflight.require_training_speed_tests({'passed': True, 'skipped': document['successes']})

    def test_auto_label_must_have_all_real_stages_and_nonempty_aligned_rows(self):
        document = self.document()
        document.update(csv_rows=1, jsonl_rows=1, accepted_count=1,
                        stages={stage:{'executed':True} for stage in ('slicer','asr','tifa','game','word_note_alignment')})
        atomic_json(self.receipt, document)
        with patch.object(preflight, 'artifact_path', return_value=self.receipt.resolve()):
            self.assertTrue(preflight.collect_label_gate('auto_label')['real_model_inference'])
            document['stages']['game']['executed'] = False
            atomic_json(self.receipt, document)
            with self.assertRaisesRegex(RuntimeError, '五阶段'):
                preflight.collect_label_gate('auto_label')
            document['stages']['game']['executed'] = True
            document['jsonl_rows'] = 0
            atomic_json(self.receipt, document)
            with self.assertRaisesRegex(RuntimeError, 'CSV/JSONL'):
                preflight.collect_label_gate('auto_label')


if __name__ == '__main__':
    unittest.main()
