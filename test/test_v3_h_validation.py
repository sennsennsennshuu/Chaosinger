"""H 验证真实接线：整句分块、相位/噪声复用、VAR/ACO JSON 与 TensorBoard。"""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from basics.config import Config, PROJECT_ROOT
from training.physical_validation import render_validation_phrase, load_validation_acoustic
from training.runner import _capture_rng
from training.waveform_training import sampling_seed, choose_windows, NoWaveformWindowError
from utils.checkpoint import CheckpointError
from test.test_v3_training_integration import make_cache, small_config, fixture_trainer, tree_equal


class HValidationTests(unittest.TestCase):
    def test_tensorboard_mirror_keeps_physical_metrics_visible(self):
        from tensorboard.compat.proto.event_pb2 import Event
        from training.tensorboard_view import filter_acoustic_event
        event = Event(step=7)
        event.summary.value.add(tag='valid/physics/waveform/pred/soft/lf_cycle_coh', simple_value=.997)
        event.summary.value.add(tag='valid/loss/lf_cycle_coherence', simple_value=.002)
        payload, removed = filter_acoustic_event(event.SerializeToString())
        self.assertEqual(removed, [])
        self.assertEqual(payload, event.SerializeToString())

    def test_chunked_full_phrase_uses_one_phase_noise_and_excludes_context_and_gaps(self):
        config = Config(task='acoustic')
        frames, hop = 210, config.audio['hop_size']
        mask = torch.ones(1, frames, dtype=torch.bool)
        supervised = mask.clone()
        supervised[:, :25] = False
        supervised[:, 120:130] = False
        supervised[:, -10:] = False
        f0 = torch.full((1, frames), 220.)
        phase = torch.arange(frames * hop).reshape(1, 1, -1).float() / 10000.
        vocoder = SimpleNamespace(generator=SimpleNamespace(upp=hop, source_phase=lambda value: phase))
        model = SimpleNamespace(wave_source=object(), flow=SimpleNamespace(
            endpoint=lambda coarse, *args, **kwargs: torch.zeros_like(coarse)))
        output = {'mel': torch.zeros(1, frames, 4), 'source_filter': torch.zeros(1, frames, 12),
            'f0': f0, 'voiced': mask, '_validation_endpoints': {0: torch.zeros(1, frames, 4)}}
        output.update(coarse_normalized_mel=torch.zeros(1, frames, 4),
            flow_hidden=torch.zeros(1, frames, 4), code=torch.zeros(1, frames, 32))
        batch = {'frame_mask': mask, 'loss_frame_mask': supervised}
        rng = torch.get_rng_state().clone()
        calls = []
        def render(vocoder, source, parameters, mel, pitch, voiced, visible, noise, *, phase):
            self.assertTrue(visible.all())
            calls.append(mel.shape[1])
            return noise[:, 0] + phase[:, 0]
        with patch('training.waveform_training.render_acoustic_waveform', side_effect=render):
            actual = render_validation_phrase(model, output, batch, config, vocoder, step=13, sequence=7)
            uncached = {key: value for key, value in output.items() if key != '_validation_endpoints'}
            replay = render_validation_phrase(model, uncached, batch, config, vocoder, step=13, sequence=7)
        torch.testing.assert_close(actual, replay, atol=0., rtol=0.)
        generator = torch.Generator().manual_seed(
            (sampling_seed(config, 13, sample_sequence=7) + 32452843) % (2**63 - 1))
        noise = torch.randn((1, 1, frames * hop), generator=generator)
        expected = torch.where(supervised.repeat_interleave(hop, 1), noise[:, 0] + phase[:, 0], 0.)
        torch.testing.assert_close(actual, expected, atol=0., rtol=0.)
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        self.assertGreater(len(calls), 1)
        self.assertLessEqual(max(calls), round(44100 / hop) + 64)

    def test_valid_short_phrase_and_missing_audio_do_not_abort_validation(self):
        from test.test_v3_preprocessing import fixture
        root = Path('artifacts/h_section_20261210/validation_tests')
        root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=root) as temporary:
            temporary = Path(temporary).resolve().relative_to(PROJECT_ROOT)
            # 正式合同允许0.25秒起的片段；验证不得沿用训练0.5秒门槛中断整轮。
            with patch('test.test_v3_training_integration.fixture', side_effect=lambda **kwargs: fixture(seconds=.30)):
                manifest = make_cache(temporary / 'short_cache')
            config = small_config(temporary / 'short_var')
            parent = fixture_trainer(config, manifest, engineering=True)
            try:
                parent.save()
            finally:
                parent.close()
            acoustic_config = small_config(temporary / 'short_aco', 'acoustic')
            acoustic_config.training.variance_checkpoint = (temporary / 'short_var/latest.json').as_posix()
            acoustic_config.training.tensorboard = True
            acoustic_config.training.tensorboard_media_interval = 1
            acoustic_config.training.num_valid_plots = 1
            trainer = fixture_trainer(acoustic_config, manifest, engineering=True)
            original_valid = trainer.valid
            try:
                sample = original_valid[0]
                with self.assertRaises(NoWaveformWindowError):
                    choose_windows(sample['frame_mask'][None], acoustic_config, 0, samples=1)
                result = trainer.validate()
                support = result['physical_samples'][0]['waveform_loss_support']
                self.assertEqual(support['short_windows'], 1)
                self.assertEqual(support['samples'], int(sample['frame_mask'].sum()) * 512)
                self.assertGreater(result['physical_metrics']['waveform']['counts']['all'], 0)
                missing = deepcopy(sample)
                missing['audio_frame_mask'] = torch.zeros_like(sample['frame_mask'])
                trainer.valid = [missing]
                result = trainer.validate()
                self.assertEqual(result['physical_samples'][0]['waveform_loss_support']['selected_phrases'], 0)
                self.assertEqual(result['physical_metrics']['waveform']['counts']['all'], 0)
            finally:
                trainer.valid = original_valid
                trainer.close()

    def test_real_var_and_aco_validation_reports_metrics_and_keeps_rng_weights(self):
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
        root = Path('artifacts/h_section_20261210/validation_tests')
        root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=root) as temporary:
            temporary = Path(temporary).resolve().relative_to(PROJECT_ROOT)
            manifest = make_cache(temporary / 'cache')
            var_config = small_config(temporary / 'var')
            var = fixture_trainer(var_config, manifest, engineering=True)
            try:
                original = deepcopy(var.model.state_dict())
                rng = _capture_rng(var.device)
                result = var.validate()
                tree_equal(self, rng, _capture_rng(var.device))
                tree_equal(self, original, var.model.state_dict())
                self.assertFalse(result['physical_metrics']['prediction_waveform_available'])
                self.assertIsNone(result['physical_metrics']['waveform']['pred']['all']['lf_cycle_coh'])
                self.assertTrue(result['physical_metrics']['state']['available']['pred'])
                self.assertGreater(result['physical_metrics']['waveform']['metric_counts']['gt']['all']['lf_cycle_coh'], 0)
                var.save()
            finally:
                var.close()
            aco_config = small_config(temporary / 'aco', 'acoustic')
            aco_config.training.variance_checkpoint = (temporary / 'var/latest.json').as_posix()
            aco_config.training.tensorboard = True
            aco_config.training.tensorboard_media_interval = 100
            aco_config.training.num_valid_plots = 0
            aco = fixture_trainer(aco_config, manifest, engineering=True)
            try:
                # 只核对 H 物理看板；预览媒体另有正式回归，避免额外八步积分。
                rng = _capture_rng(aco.device)
                with patch.object(aco.model.flow, 'endpoint', wraps=aco.model.flow.endpoint) as endpoint:
                    result = aco.validate()
                self.assertEqual(endpoint.call_count, len(aco.valid))
                tree_equal(self, rng, _capture_rng(aco.device))
                self.assertTrue(result['physical_metrics']['prediction_waveform_available'])
                waves = result['physical_metrics']['waveform']
                self.assertEqual(waves['counts']['samples'], len(aco.valid))
                self.assertGreater(waves['metric_counts']['pred']['all']['pvr_4p5_10k_db'], 0)
                self.assertIn('lf_cycle_coherence', result['losses'])
                self.assertIn('glottal_tilt', result['losses'])
                aco.writer.flush()
                tags = EventAccumulator(str(aco.output / 'tensorboard')).Reload().Tags()['scalars']
                self.assertIn('valid/physics/waveform/gt/soft/lf_cycle_coh', tags)
                self.assertIn('valid/physics/state/gt/loud/dyn_log_rms', tags)
                saved = json.loads((aco.output / 'validation_latest.json').read_text(encoding='utf-8'))
                self.assertEqual(saved['physical_metrics'], result['physical_metrics'])
                aco.save()
            finally:
                aco.close()
            # VAR 接入严格匹配的冻结 ACO 后，预测波形指标才可用。
            coupled_config = small_config(temporary / 'var_with_aco')
            coupled_config.training.validation_acoustic_checkpoint = (temporary / 'aco/latest.json').as_posix()
            coupled = fixture_trainer(coupled_config, manifest, engineering=True)
            try:
                result = coupled.validate()
                self.assertTrue(result['physical_metrics']['prediction_waveform_available'])
                self.assertIsNotNone(result['physical_metrics']['validation_acoustic']['sha256'])
                self.assertTrue(result['physical_metrics']['waveform']['available']['pred'])
                bad_tables = deepcopy(coupled.train.tables)
                bad_tables['speakers'] = {'another': 0}
                with self.assertRaisesRegex(CheckpointError, '身份表'):
                    load_validation_acoustic(coupled_config, bad_tables, 'cpu', engineering=True)
            finally:
                coupled.close()


if __name__ == '__main__':
    unittest.main()
