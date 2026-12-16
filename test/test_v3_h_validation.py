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
from training.physical_validation import (render_validation_phrase, load_validation_acoustic,
                                          validation_physical_metrics)
from training.runner import _capture_rng
from training.waveform_training import sampling_seed, choose_windows, NoWaveformWindowError
from utils.checkpoint import CheckpointError
from test.test_v3_training_integration import make_cache, small_config, fixture_trainer, tree_equal


class HValidationTests(unittest.TestCase):
    @torch.no_grad()
    def test_real_flow_replay_and_vocoder_are_independent_of_cache_and_padding(self):
        from modules.neural.acoustic_waveform import FrozenVocoder
        from modules.neural.split import AcousticSinger
        from test.test_v3_coupled_endpoint import example
        from training.waveform_training import coupled_waveform_objectives

        # 固定小型 ACO 初始化，经过真实八步终点和冻结 PC-NSF；恒零终点
        # 无法揭示非零 step 下抽窗种子与乐句噪声种子的差别。
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(1317)
            config = small_config(Path('test'), 'acoustic')
            config.loss.waveform = 0.
            model = AcousticSinger(config, 8, 1, 1).eval()
            vocoder = FrozenVocoder(Path(config.vocoder_checkpoint)).cpu()
            batch = example(config, frames=61)
            output = model(batch)
            coupled_waveform_objectives(model, output, batch, config, vocoder,
                step=13, sample_sequence=7, collect_endpoints=True)
        self.assertIn(0, output['_validation_endpoints'])

        def render(data, inputs):
            return render_validation_phrase(model, data, inputs, config, vocoder, step=13, sequence=7)

        reference = render(output, batch)
        self.assertGreater(float(reference.abs().max()), 0.)
        uncached = {k: v for k, v in output.items() if k != '_validation_endpoints'}
        with self.subTest(replay=True):
            torch.testing.assert_close(render(uncached, batch), reference, atol=0., rtol=0.)

        # MiniNSF 会读取下一帧 F0 做线性扫频，尾部即便补零也不应改变最后一帧。
        padded = dict(output)
        for key in ('f0', 'voiced', 'mel', 'source_filter', 'coarse_normalized_mel', 'flow_hidden', 'code'):
            padding = (0, 5) if output[key].ndim == 2 else (0, 0, 0, 5)
            padded[key] = torch.nn.functional.pad(output[key], padding)
        inputs = {**batch, 'frame_mask': torch.nn.functional.pad(batch['frame_mask'], (0, 5))}
        for cached, value in ((True, 0.), (True, float('nan')), (False, float('nan'))):
            if not cached:
                del padded['_validation_endpoints']
            padded['f0'][:, 61:] = value
            with self.subTest(cached=cached, padding=value):
                actual = render(padded, inputs)
                expected = torch.nn.functional.pad(reference, (0, 5 * config.audio['hop_size']))
                torch.testing.assert_close(actual, expected, atol=0., rtol=0.)

        # 单帧清音无 F0 观测，不能把累加相位污染到后续所有有声帧。
        # 同样的非有限值若来自真正计分的有声帧，必须明确报错。
        pitch, voiced = output['f0'].clone(), output['voiced'].clone()
        pitch[:, 8], voiced[:, 8] = 0., False
        silent = render({**output, 'f0': pitch, 'voiced': voiced}, batch)
        pitch[:, 8] = float('nan')
        actual = render({**output, 'f0': pitch, 'voiced': voiced}, batch)
        torch.testing.assert_close(actual, silent, atol=0., rtol=0.)
        with self.assertRaises(FloatingPointError):
            render({**output, 'f0': pitch}, batch)
        for key in ('f0', 'voiced'):
            with self.subTest(key=key), self.assertRaises(ValueError):
                render({**output, key: output[key][:, :1]}, batch)

    def test_gt_masks_keep_strata_and_spectral_support_distinct(self):
        from test.test_v3_h_metrics import state_case, harmonic_case
        config = Config(task='variance')
        output, batch, _ = state_case(frames=48)
        batch['waveform'], batch['f0'], _, _ = harmonic_case(frames=48)
        for key, section in (('loss_frame_mask', slice(0, 3)), ('audio_frame_mask', slice(20, 22)),
                             ('voiced_mask', slice(44, 48)), ('f0_mask', slice(32, 34))):
            batch[key] = batch['frame_mask'].clone()
            batch[key][:, section] = False
        # 清浊未知不能进入强弱分层；仅音高未知的有声帧仍有可信响度，
        # 但所有覆盖该段的 GT 谐波窗都应退出，不能只剔除窗中心。
        result = validation_physical_metrics(None, output, batch, config, None)
        waves, states = result['waveform'], result['state']
        self.assertEqual(waves['counts']['all'], 39)
        self.assertEqual(waves['samples'][0]['counts'], states['samples'][0]['counts'])
        self.assertEqual(waves['samples'][0]['thresholds'], states['samples'][0]['thresholds'])
        # 三段连续有声支持长度 17、10、10，4096 点整窗各扣除 7 帧。
        self.assertEqual(waves['metric_counts']['gt']['all']['lf_cycle_coh'], 16)
        for key in ('voiced_mask', 'f0_mask'):
            with self.subTest(key=key), self.assertRaises(ValueError):
                validation_physical_metrics(None, output, {**batch, key: batch[key][:, :1]}, config, None)
        with self.assertRaisesRegex(ValueError, 'sample_rate'):
            validation_physical_metrics(None, output, {**batch, 'sample_rate': 22050}, config, None)

    def test_tensorboard_mirror_keeps_physical_metrics_visible(self):
        from tensorboard.compat.proto.event_pb2 import Event
        from training.tensorboard_view import filter_acoustic_event
        event = Event(step=7)
        event.summary.value.add(tag='valid/physics/waveform/pred/soft/lf_cycle_coh', simple_value=.997)
        event.summary.value.add(tag='valid/loss/lf_cycle_coherence', simple_value=.002)
        event.summary.value.add(tag='preview/sample_00/mel').image.width = 128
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
                # PVR 需要完整的连续有声窗。固定未训练夹具的清浊分类，避免其它层
                # 初始化消耗的随机数变化使测试偶然没有可测窗口；保留真实推理及断言。
                with torch.no_grad():
                    var.model.prior.voicing.weight[0].zero_()
                    var.model.prior.voicing.bias[0].fill_(8.)
                    for name in ('prior.voicing.weight', 'prior.voicing.bias'):
                        var.ema[name].copy_(var.model.state_dict()[name])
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
