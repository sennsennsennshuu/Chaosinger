"""H 只改变训练目标：固定32维合同、旧完整检查点推理与配置篡改拒绝。"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
import unittest

from basics.contract import STATE_DIM, ONNX_INTERFACE, contract_hash
from basics.config import config_from_dict, config_fingerprint, inference_config_fingerprint
from test import test_v3_inference_checkpoint as checkpoint_fixture


H_FIELDS = {'loss': ('lf_cycle_coherence', 'glottal_tilt', 'state_coupling_diff',
    'glide_edge_weight', 'glide_edge_seconds'),
    'training': ('dynamic_range_oversample', 'dynamic_range_oversample_max',
        'validation_acoustic_checkpoint')}


def fingerprint(values):
    return hashlib.sha256(json.dumps(values, sort_keys=True, ensure_ascii=False,
        allow_nan=False).encode('utf-8')).hexdigest()


class HCompatibilityTests(unittest.TestCase):
    def setUp(self):
        # 复用已验证的正式配置/根检查点夹具；不创建正式随机权重或写入模型目录。
        self.fixture = checkpoint_fixture.CheckpointRootTests('test_valid_root_hash_contract_and_tables_accepted_before_model_build')
        self.fixture.setUp()

    def tearDown(self):
        self.fixture.tearDown()

    def old_payload(self):
        payload = deepcopy(self.fixture.payload)
        for section, names in H_FIELDS.items():
            for name in names:
                payload['config'][section].pop(name)
        payload['config_hash'] = fingerprint(payload['config'])
        return payload

    def test_damaged_cache_model_binding_rejected_before_loading_models(self):
        from preprocessing.v3_cache import _validate_reader_binding
        # 损坏的模型引用不得改用当前默认权重，也不应到深层才触发属性访问异常。
        for models in (None, [], {}, {'vr': {}, 'rmvpe': {'model': 'invalid'}}):
            with self.subTest(models=models), self.assertRaisesRegex(ValueError, 'producer'):
                _validate_reader_binding({'binding': {'models': models}})

    def test_h_preserves_exact_state_contract_and_onnx_interface(self):
        self.assertEqual(STATE_DIM, 32)
        self.assertEqual(ONNX_INTERFACE, 'chaosinger.v3.onnx.v1')
        self.assertEqual(contract_hash(), '0a40d7e30f374f0176497172606ea2ca9911a00ca00cd0820d0f9224ca9e9fbb')

    def test_old_complete_checkpoint_keeps_its_original_hash_for_inference(self):
        payload = self.old_payload()
        actual = self.fixture.read(payload)
        self.assertEqual(actual['config_hash'], payload['config_hash'])
        self.assertEqual(actual['resolved_config'].loss.lf_cycle_coherence, .05)
        self.assertNotEqual(config_fingerprint(actual['resolved_config']), payload['config_hash'])

    def test_recomputed_hash_does_not_allow_missing_non_h_model_field(self):
        payload = self.old_payload()
        payload['config']['model'].pop('mel_std')
        payload['config_hash'] = fingerprint(payload['config'])
        with self.assertRaisesRegex(ValueError, 'config_hash'):
            self.fixture.read(payload)

    def test_old_hash_still_rejects_audio_or_model_tampering(self):
        payload = self.old_payload()
        payload['config']['model']['mel_mean'] = -2.
        with self.assertRaisesRegex(ValueError, 'config_hash'):
            self.fixture.read(payload)

    def test_new_complete_configuration_retains_strict_fingerprint(self):
        raw = self.fixture.payload['config']
        config = config_from_dict(raw)
        self.assertEqual(inference_config_fingerprint(config, raw), config_fingerprint(config))


if __name__ == '__main__':
    unittest.main()
