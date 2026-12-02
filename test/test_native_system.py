"""七项集成检查：只用合成张量和临时夹具；不读语料、不执行 optimizer.step。"""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from basics.config import Config, config_from_dict, project_path
from basics.controls import (CATEGORIES, CONTROL_DIM, CONTROL_NAMES,
                             encode_overrides, registry, registry_hash)
from modules.neural.model import NeuralSinger
from modules.neural.objective import NativeObjective


def tiny_config() -> Config:
    values = Config().to_dict()
    values['model'].update(hidden_size=32, num_heads=2, encoder_layers=1, state_layers=1,
        phonator_layers=1, flow_layers=1, ffn_multiplier=2, kernel_size=3, dropout=0., flow_steps=2)
    values['training'].update(device='cpu', precision='fp32')
    values['loss'].update(flow_start_step=0, flow_warmup_steps=1)
    return config_from_dict(values)


def synthetic_batch() -> dict[str, torch.Tensor]:
    batch_size, frames, phones = 2, 24, 4
    valid = torch.arange(frames)[None, :] < torch.tensor([24, 17])[:, None]
    mapping = torch.arange(frames)[None, :].expand(batch_size, -1) // 6 + 1
    mapping = torch.where(valid, mapping, 0)
    batch = {
        'tokens': torch.tensor([[1, 2, 3, 4], [1, 2, 3, 4]]),
        'token_mask': torch.ones(batch_size, phones, dtype=torch.bool),
        'token_durations': torch.stack([(mapping == i).sum(-1) for i in range(1, phones + 1)], -1),
        'speaker_id': torch.tensor([0, 1]), 'language_id': torch.tensor([0, 1]),
        'mel2ph': mapping, 'frame_mask': valid,
        'note_midi': torch.full((batch_size, frames), 69.),
        'note_rest': torch.zeros(batch_size, frames, dtype=torch.bool),
        'note_phase': torch.linspace(0, 1, frames)[None].expand(batch_size, -1),
        'phone_phase': (torch.arange(frames) % 6 / 6.)[None].expand(batch_size, -1),
        'note_duration': torch.ones(batch_size, frames),
        'mel': -5 + torch.randn(batch_size, frames, 128) * .2,
        'f0': torch.full((batch_size, frames), 440.) * valid,
        'voiced': valid.clone(),
    }
    return batch


class NativeSystemChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        torch.set_num_threads(2)
        torch.manual_seed(20261121)

    def test_control_contract_and_unknown_masks(self) -> None:
        with self.assertRaises(ValueError):
            encode_overrides({'mel_energy': .5}, 10, .01)
        values = encode_overrides({'vibrato_extent_cents': [[0, 0], [.1, 100]], 'onset': 'balanced'}, 10, .01)
        self.assertAlmostEqual(float(values['controls'][5, 11]), -.5, places=5)
        self.assertEqual(len(CONTROL_NAMES), 12)

    def test_registration_curve_and_legacy_controls(self) -> None:
        curve = [[0., {'chest': 1.}], [.04, {'head': 1.}]]
        encoded = encode_overrides({'registration_weights': curve, 'onset': 'breathy'}, 6, .01)
        expected_head = np.array([0., .25, .5, .75, 1., 1.], dtype=np.float32)
        np.testing.assert_array_equal(encoded['registration_weights'][:, 1], expected_head)
        np.testing.assert_array_equal(encoded['registration_weights'][:, 0], 1. - expected_head)
        np.testing.assert_array_equal(encoded['registration_weights'].sum(axis=1), np.ones(6))
        np.testing.assert_array_equal(encoded['onset'], np.ones(6, dtype=np.int64))
        np.testing.assert_array_equal(encode_overrides({'registration': 'head'}, 2, .01)['registration_weights'],
                                      [[0., 1., 0., 0.], [0., 1., 0., 0.]])
        legacy = encode_overrides({'registration': 'head'}, 2, .01, continuous_registration=False)
        np.testing.assert_array_equal(legacy['registration'], [1, 1])
        self.assertNotIn('registration_weights', legacy)
        for controls in ({'registration': 'head', 'registration_weights': {'head': 1.}},
                         {'registration_weights': {'head': True}}, {'registration_weights': {'head': .7}},
                         {'registration_weights': {'chest': 1.2, 'mix': -.2}},
                         {'registration_weights': {'chest': float('nan')}},
                         {'registration_weights': [[.1, {'head': 1.}], [.1, {'chest': 1.}]]}):
            with self.subTest(controls=controls), self.assertRaises(ValueError):
                encode_overrides(controls, 6, .01)
        with self.assertRaisesRegex(ValueError, '重新导出'):
            encode_overrides({'registration_weights': {'head': .5, 'chest': .5}}, 6, .01,
                             continuous_registration=False)

    def test_both_routes_attention_and_control_gradients(self) -> None:
        config, batch = tiny_config(), synthetic_batch()
        model = NeuralSinger(config, 8, 2, 2).train()
        result = model(batch, sample_posterior=True, compute_flow=True)
        total, metrics = NativeObjective(config)(result, batch, step=9000)
        self.assertTrue(bool(torch.isfinite(total)))
        self.assertTrue(all(not value.requires_grad for value in metrics.values()))
        control_gradient = torch.autograd.grad(result['prior']['mel'].square().mean(), result['prior']['code'], retain_graph=True)[0]
        native = control_gradient[..., :CONTROL_DIM][batch['frame_mask']].abs().sum(0)
        self.assertTrue(bool((native > 0).all()), native)
        total.backward()
        self.assertGreater(float(model.pitch.weight.grad[2].abs().sum()), 0.)
        for name in ('prior.mean.weight', 'posterior.mean.weight', 'phonator.layers.0.attention.qkv.weight', 'flow.output.weight'):
            gradient = dict(model.named_parameters())[name].grad
            self.assertIsNotNone(gradient, name)
            self.assertTrue(bool(torch.isfinite(gradient).all()), name)
            self.assertGreater(float(gradient.abs().sum()), 0., name)

    def test_prior_is_independent_of_reference_audio(self) -> None:
        model = NeuralSinger(tiny_config(), 8, 2, 2).eval()
        first = synthetic_batch()
        changed = {key: value.clone() for key, value in first.items()}
        changed['mel'] += 3
        changed['f0'] *= 1.2
        with torch.no_grad():
            a = model(first, sample_posterior=False, compute_flow=False)
            b = model(changed, sample_posterior=False, compute_flow=False)
            self.assertTrue(torch.equal(a['prior']['mel'], b['prior']['mel']))
            self.assertFalse(torch.equal(a['posterior']['mel'], b['posterior']['mel']))
            generated = model.infer(first, steps=2, seed=8)
            repeated = model.infer(changed, steps=2, seed=8)
            self.assertTrue(torch.equal(generated['mel'], repeated['mel']))
            self.assertEqual(float(generated['mel'][~first['frame_mask']].abs().sum()), 0.)
            # rate=0 时，快速变化的 extent 也不能偷运另一个颤音频率。
            override = {'controls': torch.zeros(2, 24, CONTROL_DIM), 'control_mask': torch.zeros(2, 24, CONTROL_DIM)}
            override['controls'][..., 10] = -1
            override['controls'][..., 11] = torch.sin(2 * np.pi * 5 * torch.arange(24) * 512 / 44100)
            override['control_mask'][..., 10:12] = 1
            zero_rate = model.infer(first, override, use_flow=False)
            self.assertEqual(float(zero_rate['vibrato_cents'].abs().sum()), 0.)
            # 0.01Hz 的载波在此乐句不足一周期；1Hz幅度输入不能在这个周期内改变实际幅度。
            model.phase.weight.zero_()
            model.phase.bias.fill_(float(np.arctanh(.5)))
            override['controls'][..., 10] = 2 * .01 / 12 - 1
            override['controls'][..., 11] = .8 * torch.sin(2 * np.pi * torch.arange(24) * 512 / 44100)
            low_rate = model.infer(first, override, use_flow=False)
            for row in range(2):
                applied = low_rate['controls'][row, first['frame_mask'][row], 11]
                self.assertLess(float(applied.max() - applied.min()), 1e-6)
            # 固定相位偏置，确认内部未知标签区间不会暂停真实经过的颤音时间。
            model.phase.weight.zero_()
            model.phase.bias.zero_()
            override['controls'][..., 10] = 2 * 5 / 12 - 1
            override['controls'][..., 11] = 2 * 30 / 200 - 1
            continuous = model.infer(first, override, use_flow=False)
            holes = {key: value.clone() for key, value in first.items()}
            holes['frame_mask'][:, 4:9] = False
            interrupted = model.infer(holes, override, use_flow=False)
            valid = holes['frame_mask']
            torch.testing.assert_close(continuous['vibrato_cents'][valid], interrupted['vibrato_cents'][valid], atol=2e-5, rtol=1e-5)

    def test_note_cents_zero_events_and_ties(self) -> None:
        from inference.native_score import plan_score
        from preprocessing.adapters import parse_note_name
        self.assertAlmostEqual(parse_note_name('G#4-6')[0], 67.94, places=6)
        config = tiny_config()
        model = NeuralSinger(config, 4, 1, 1).eval()
        dt = config.audio['hop_size'] / config.audio['sample_rate']
        score = {'schema_version': 2, 'speaker': 'Myun', 'language': 'ja', 'controls': {},
            'notes': [{'midi': 60, 'duration': 2.4 * dt, 'phonemes': ['k']},
                      {'midi': 60, 'duration': .2 * dt, 'phonemes': ['a']},
                      {'midi': 60, 'duration': .2, 'phonemes': ['a']},
                      {'midi': 62, 'duration': .2, 'tie': True},
                      {'midi': None, 'duration': .1}]}
        plan = plan_score(score, model, config, {'<pad>': 0, 'ja:k': 1, 'ja:a': 2, 'ja:SP': 3},
                          {'Myun': 0}, {'ja': 0}, torch.device('cpu'))
        self.assertEqual(plan.metadata['zero_frame_note_events'], [1])
        self.assertEqual(int(plan.batch['tokens'].shape[1]), 4)
        mapping = plan.batch['mel2ph'][0]
        self.assertEqual(int((mapping == 2).sum()), 0)
        self.assertGreater(int((mapping == 3).sum()), 20)
        self.assertEqual(int(plan.batch['token_durations'].sum()), len(mapping))

    def test_atomic_checkpoint_retention_and_native_bundle(self) -> None:
        from deployment.native import export_bundle, verify_bundle
        from inference.native import read_inference_checkpoint
        from utils.checkpoint import CheckpointManager, capture_rng_state, stable_hash
        config = tiny_config()
        model = NeuralSinger(config, 4, 1, 1)
        tables = {'vocabulary': {'<pad>': 0, 'ja:k': 1, 'ja:a': 2, 'ja:SP': 3}, 'speakers': {'Myun': 0}, 'languages': {'ja': 0}}
        data = {'source': 'synthetic_fixture_only', 'records': 2}
        metadata = {'config': config.to_dict(), 'config_hash': stable_hash(config.to_dict()),
            'registry': registry(), 'registry_hash': registry_hash(),
            'vocabularies': tables, 'vocabulary_hashes': {key: stable_hash(value) for key, value in tables.items()},
            'data': {**data, 'fingerprint': stable_hash(data)}}
        payload = {'format_version': 1, 'kind': 'training', 'step': 1, 'metadata': metadata,
            'rng': capture_rng_state(), 'model': model.state_dict(), 'ema': None,
            'config': config.to_dict(), 'registry_hash': registry_hash(), **tables}
        root = project_path('test/.tmp', output=True)
        root.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=root) as temporary:
            relative = Path(temporary).relative_to(project_path('.')).as_posix()
            manager = CheckpointManager(relative, keep_checkpoints=1)
            def validator(value):
                model.load_state_dict(value['model'], strict=True)
            first = manager.save(payload, expected_metadata=metadata, validator=validator)
            before = (Path(temporary) / 'latest.json').read_bytes()
            invalid = dict(payload, model=dict(payload['model']))
            invalid['model']['phone.weight'] = payload['model']['phone.weight'][:-1]
            with self.assertRaises(RuntimeError):
                manager.save(invalid, expected_metadata=metadata, validator=validator)
            self.assertEqual(before, (Path(temporary) / 'latest.json').read_bytes())
            second = manager.save(dict(payload, step=2), expected_metadata=metadata, validator=validator)
            self.assertFalse(project_path(first['path']).exists())
            loaded = read_inference_checkpoint(relative + '/latest.json')
            self.assertEqual(loaded['step'], 2)
            manager.load(relative + '/latest.json', expected_metadata=metadata, validator=validator)
            export_bundle(relative + '/latest.json', relative + '/bundle')
            self.assertIsNotNone(verify_bundle(Path(temporary) / 'bundle/model.pt'))
            self.assertEqual(read_inference_checkpoint(relative + '/bundle/model.pt')['step'], 2)

    def test_synthetic_timeline_npz_collation_without_vocal_labels(self) -> None:
        from preprocessing.adapters import _events
        from preprocessing.pipeline import _make_features
        from training.data import FEATURE_FIELDS, FRAME_FIELDS, PreparedDataset, collate_batch, table_fingerprint
        from utils.audio import AudioSpec
        spec = AudioSpec()
        dt = spec.hop_size / spec.sample_rate
        tables = {'vocabulary': {'<pad>': 0, 'ja:k': 1, 'ja:a': 2},
                  'speakers': {'Myun': 0}, 'languages': {'ja': 0}}
        notes = _events(['A4', 'rest'], [7 * dt, 3 * dt])
        notes[0].update(midi=69., rest=False, cents=0.)
        notes[1].update(midi=None, rest=True, cents=0.)
        record = {'schema_version': 1, 'uid': 'synthetic', 'dataset': 'fixture', 'singer': 'Myun',
            'language': 'ja', 'audio': 'test/synthetic_fixture_not_a_file.wav', 'group': 'fixture-song',
            'metadata': {'phone_events': _events(['k', 'a'], [2 * dt, 6 * dt]), 'note_events': notes}}
        class FakeMel:
            def __call__(self, samples):
                return torch.full((1, samples.shape[-1] // spec.hop_size, 128), -5.)
        class FakePitch:
            def extract(self, waveform, sample_rate, n_frames, hop_size):
                values = np.full(n_frames, 440., np.float32)
                values[:3] = 0
                return values
        wave = np.zeros(10 * spec.hop_size + 123, np.float32)
        arrays, item = _make_features(record, {'start_sample': 0, 'end_sample': len(wave)}, wave,
                                     FakeMel(), FakePitch(), spec, tables, final=True)
        self.assertEqual(set(arrays), FEATURE_FIELDS)
        self.assertEqual(int(arrays['frame_mask'].sum()), 8)
        self.assertEqual(item['metadata']['segment']['unframed_tail_samples'], 123)
        self.assertTrue(bool(arrays['voiced'][7]))
        self.assertEqual(item['metadata']['score_consistency']['conflict_frames'], 1)
        from basics.masking import supervision_mask
        self.assertFalse(bool(supervision_mask(arrays)[7]))
        root = project_path('test/.tmp', output=True)
        root.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=root) as temporary:
            directory = Path(temporary)
            relative = directory.relative_to(project_path('.')).as_posix()
            for name, table in tables.items():
                (directory / f'{name}.json').write_text(json.dumps(table), encoding='utf-8')
            records = []
            for index, frames in enumerate((10, 7)):
                values = {key: value.copy() for key, value in arrays.items()}
                for key in FRAME_FIELDS:
                    values[key] = values[key][:frames]
                values['token_durations'] = np.bincount(values['mel2ph'], minlength=3)[1:].astype(np.int64)
                feature = f'{relative}/sample_{index}.npz'
                np.savez_compressed(project_path(feature), **values)
                records.append({**item, 'uid': f'synthetic:{index}', 'feature': feature, 'num_frames': frames,
                    'registry_hash': registry_hash(), 'table_fingerprint': table_fingerprint(tables), 'audio_spec': spec.to_dict()})
            manifest = relative + '/fixture.jsonl'
            project_path(manifest).write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in records), encoding='utf-8')
            dataset = PreparedDataset(manifest)
            batch = collate_batch([dataset[0], dataset[1]])
            self.assertEqual(tuple(batch['mel'].shape), (2, 10, 128))
            self.assertFalse(bool(batch['frame_mask'][1, 7:].any()))
            model = NeuralSinger(tiny_config(), 3, 1, 1).eval()
            with torch.no_grad():
                output = model(batch, sample_posterior=False, compute_flow=False)
                total, _ = NativeObjective(tiny_config())(output, batch, step=0)
            self.assertTrue(bool(torch.isfinite(total)))

    # 公开仓库不分发外部资产。缺少任一文件时明确标记前置条件未满足，
    # 不把没有运行过的真实权重验证记为通过，也不自动下载任何模型。
    @unittest.skipUnless(all(Path(name).is_file() for name in (
        'checkpoints/pc_nsf_hifigan_44.1k_hop512_128bin_2025.02/model.ckpt',
        'checkpoints/pc_nsf_hifigan_44.1k_hop512_128bin_2025.02/config.json',
        'checkpoints/rmvpe/model.pt',
    )), '需要自行准备匹配的外部声码器、配置和音高提取权重；源码仓库不附模型')
    def test_real_vocoder_weights_mel_shape_and_input_gradient(self) -> None:
        from utils.audio import AudioSpec, MelSpectrogram
        from modules.vocoders.pc_nsf import PCNSFHiFiGAN
        from preprocessing.pitch import RMVPEPitch
        spec = AudioSpec()
        feature = MelSpectrogram(spec)(torch.zeros(2, 4 * spec.hop_size))
        self.assertEqual(tuple(feature.shape), (2, 4, 128))
        self.assertTrue(bool(torch.isfinite(feature).all()))
        vocoder = PCNSFHiFiGAN('checkpoints/pc_nsf_hifigan_44.1k_hop512_128bin_2025.02/model.ckpt', spec)
        mel = torch.full((2, 4, 128), -5., requires_grad=True)
        f0 = torch.tensor([[220.] * 4, [440.] * 4], requires_grad=True)
        audio = vocoder(mel, f0)
        self.assertEqual(tuple(audio.shape), (2, 2048))
        self.assertTrue(bool(torch.isfinite(audio).all()))
        audio.square().mean().backward()
        self.assertGreater(float(mel.grad.abs().sum()), 0.)
        self.assertTrue(bool(torch.isfinite(f0.grad).all()))
        self.assertTrue(all(not parameter.requires_grad for parameter in vocoder.parameters()))
        # 仅加载和严格校验真实 RMVPE 权重，不对任何真实音频运行音高观察。
        pitch = RMVPEPitch('checkpoints/rmvpe/model.pt', device='cpu')
        self.assertIsNotNone(pitch)


if __name__ == '__main__':
    unittest.main(verbosity=2)
