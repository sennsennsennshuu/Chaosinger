"""仅用少量内存样本对照逐句验证。真实 VAR、ACO、八步 Flow 和冻结 PC-NSF。

从项目根运行 env/Scripts/python.exe -B -m unittest test.test_v3_aco_validation -v。
拦截最后的 JSON 写入，不创建模型目录、训练断点、缓存或验收回执。
"""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch

from basics.config import Config, ModelConfig
from modules.neural.acoustic_waveform import FrozenVocoder
from modules.neural.split import AcousticSinger, VarianceSinger
from test.test_v3_coupled_endpoint import example
from training import aco_validation as fast
from training.physical_metrics import aggregate_physical_metrics, aggregate_state_physical_metrics
from training.physical_validation import validation_physical_metrics
from training.runner import Trainer, _capture_rng, _restore_rng, _to
from training.v3_data import collate_v3


def _item(config, index, frames):
    """每句有独立音素、帧、原始音频轴，额外保留未满一个 hop 的尾数。"""
    batch = example(config, frames=frames)
    item = {name: value[0] for name, value in batch.items()}
    mask = item['frame_mask']
    item.update(uid=f'测试句_{index}', audio_frame_mask=mask.clone(), voiced_mask=mask.clone(),
                f0_mask=mask.clone(), loss_frame_mask=mask.clone(),
                macro_env=torch.rand(frames, 12), macro_mask=torch.ones(frames, 12, dtype=torch.bool),
                macro_weight=torch.rand(frames, 12), hop_size=torch.tensor(config.audio['hop_size']),
                sample_rate=torch.tensor(config.audio['sample_rate']))
    item['waveform'] = torch.cat((item['waveform'], torch.zeros(index + 1)))
    item['f0_mask'][1] = False
    item['voiced_mask'][-2] = False
    return item


def _owner(lengths, *, plots=0, precision='fp32'):
    """使用真实 Trainer 的条件、目标、预览方法，仅绕过与本验证无关的训练初始化。"""
    owner = Trainer.__new__(Trainer)
    device = torch.device('cuda', 0) if torch.cuda.is_available() else torch.device('cpu')
    owner.device = owner.teacher_device = owner.validation_device = device
    # 两版旧门禁的启用辅助函数不同，显式启用两条损失，避免测试依赖某一版门禁。
    owner.config = config = Config(task='acoustic')
    config.training.waveform_samples = config.training.flow_endpoint_samples = 2
    config.loss.waveform_start_step = config.loss.flow_endpoint_start_step = 0
    config.loss.waveform_warmup_steps = config.loss.flow_endpoint_warmup_steps = 1
    config.model = ModelConfig(hidden_size=16, num_heads=2, encoder_layers=1, state_layers=1,
        phonator_layers=1, flow_layers=1, ffn_multiplier=4, kernel_size=3)
    config.training.max_batch_size = 4
    config.training.num_workers = 2
    config.training.precision = precision
    config.training.tensorboard_media_interval = 1
    config.training.num_valid_plots = plots
    config.training.val_with_vocoder = True
    config.loss.flow_start_step = 0
    config.loss.flow_warmup_steps = 1
    owner.step, owner.microbatch, owner.rank, owner.distributed = 17, 41, 0, False
    owner.window = SimpleNamespace(stage_start=50000)
    owner.output = Path('test')
    owner.monitor = Mock()
    owner.model = AcousticSinger(config, 8, 1, 1).to(device).train()
    owner.ema = deepcopy(owner.model.state_dict())
    owner.ema['mel.bias'].add_(.1)
    # 使微观声源和接触商也依赖真实前向，避免零初始化掩盖接线错误。
    owner.ema['source_filter.weight'].normal_(std=.01)
    teacher_config = deepcopy(config)
    teacher_config.task = 'variance'
    owner.teacher = VarianceSinger(teacher_config, 8, 1, 1).to(device).eval().requires_grad_(False)
    owner.teacher.prior.voicing.bias[0] = 5.
    owner.vocoder = FrozenVocoder(Path(config.vocoder_checkpoint)).to(device)
    owner.valid = [_item(config, i, frames) for i, frames in enumerate(lengths)]
    return owner


@torch.no_grad()
def _reference(owner):
    """直接走原逐句实现，避免 runner 接入快速分派后拿快速路径自己做基准。"""
    rng = _capture_rng(owner.device)
    original = deepcopy(owner.model.state_dict())
    was_training = owner.model.training
    losses, physics = [], []
    try:
        owner.model.load_state_dict(owner.ema)
        owner.model.eval()
        for i, item in enumerate(owner.valid):
            batch = owner.condition(_to(collate_v3([item]), owner.device), validation=True)
            with owner.autocast(owner.device):
                output = owner.model(batch)
                terms = owner._objectives(owner.model, output, batch, vocoder=owner.vocoder, validation=True)
                owner._preview(owner.model, owner.vocoder, output, batch, i)
                physics.append(validation_physical_metrics(owner.model, output, batch, owner.config,
                    owner.vocoder, step=owner.global_step, sequence=owner.microbatch))
            losses.append({k: float(v) for k, v in terms.items()})
    finally:
        owner.model.load_state_dict(original)
        owner.model.train(was_training)
        _restore_rng(rng, owner.device)
    return losses, physics


class AcoValidationTests(unittest.TestCase):
    def setUp(self):
        # 测试夹具初始化本身也隔离随机状态，方便与其它验证测试同进程运行。
        device = torch.device('cuda', 0) if torch.cuda.is_available() else torch.device('cpu')
        self.addCleanup(_restore_rng, _capture_rng(device), device)
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        torch.manual_seed(141)

    def _check_restored(self, owner, weights, rng, threads):
        self.assertTrue(owner.model.training)
        self.assertEqual(torch.get_num_threads(), threads)
        for key, value in owner.model.state_dict().items():
            self.assertTrue(torch.equal(value, weights[key]), key)
        for key, value in _capture_rng(owner.device).items():
            if torch.is_tensor(value):
                self.assertTrue(torch.equal(value, rng[key]), key)
            else:
                self.assertEqual(value, rng[key], key)

    def test_full_validation_matches_original_per_phrase(self):
        # 长句跨多个物理渲染块，短句触发真实短窗，内部断口两侧都不足安全
        # 上下文但仍可测量整句。最后一句音频全缺，同样要保留样本和等权分母。
        owner = _owner((97, 16, 16, 41, 20))
        owner.valid[0]['loss_frame_mask'][:3] = False
        owner.valid[2]['frame_mask'][-2:] = False
        owner.valid[3]['audio_frame_mask'][18] = False
        owner.valid[3]['mel'][18] = float('nan')
        owner.valid[4]['audio_frame_mask'].zero_()
        expected, physical = _reference(owner)
        weights, rng = deepcopy(owner.model.state_dict()), _capture_rng(owner.device)
        torch.set_num_threads(2)
        with patch.object(fast, 'atomic_json') as save, patch.object(
                fast, '_commit', wraps=fast._commit) as commit, patch.object(
                owner.model.flow, 'endpoint', wraps=owner.model.flow.endpoint) as endpoint, patch.object(
                fast, 'render_acoustic_waveform', wraps=fast.render_acoustic_waveform) as render:
            result = fast.validate_aco(owner)
        self._check_restored(owner, weights, rng, 2)
        self.assertEqual(result['samples'], len(owner.valid))
        self.assertEqual(result['step'], 50017)
        self.assertEqual(result['weights'], 'ema')
        self.assertEqual(result['device'], str(owner.device))
        save.assert_called_once_with(owner.output / 'validation_latest.json', result)
        json.dumps(result, ensure_ascii=False, allow_nan=False)
        self.assertTrue(all(call.kwargs['steps'] == 8 for call in endpoint.call_args_list))
        self.assertTrue(any(call.args[0].shape[0] > 1 for call in endpoint.call_args_list))
        self.assertTrue(any(call.args[3].shape[0] > 1 for call in render.call_args_list))
        for call in render.call_args_list:
            self.assertTrue(call.args[6].all(), '声码器不能接收补齐帧或音频孔洞')
        records = commit.call_args.args[1]
        for i, (losses, metrics) in enumerate(records):
            self.assertEqual(set(losses), set(expected[i]))
            for key, value in losses.items():
                # CPU FFT 与 CUDA FFT、批量和单句卷积允许小误差，不允许跨句换噪声。
                self.assertAlmostEqual(value, expected[i][key], delta=2e-4, msg=f'{i}/{key}')
            self.assertEqual(metrics['waveform_loss_support'], physical[i]['waveform_loss_support'])
            self.assertEqual(metrics['state']['samples'][0]['uid'], owner.valid[i]['uid'])
            for kind in ('state', 'waveform'):
                actual, original = metrics[kind], physical[i][kind]
                for key in ('counts', 'metric_counts', 'paired_counts', 'delta_counts', 'gt'):
                    self.assertEqual(actual[key], original[key], f'{i}/{kind}/{key}')
                for name, value in actual['pred']['all'].items():
                    baseline = original['pred']['all'][name]
                    if baseline is None:
                        self.assertIsNone(value)
                    else:
                        self.assertAlmostEqual(value, baseline, delta=.05 if kind == 'waveform' else .001,
                                               msg=f'{i}/{kind}/{name}')
        for key, value in result['losses'].items():
            mean = sum(row.get(key, 0.) for row in expected) / len(expected)
            self.assertAlmostEqual(value, mean, delta=2e-4, msg=key)
        for name, aggregate in (('state', aggregate_state_physical_metrics),
                                ('waveform', aggregate_physical_metrics)):
            self.assertEqual(result['physical_metrics'][name],
                             aggregate([v[name] for v in result['physical_samples']]))
        owner.monitor.scalars.assert_called_once_with('valid', result['losses'], owner.global_step)
        owner.monitor.physical_scalars.assert_called_once()

    def test_preview_and_disabled_schedules_keep_full_physics(self):
        # 关闭两类 coupled 时仍需真实八步波形和预览，支持字段按原协议为 None。
        owner = _owner((24, 15, 19, 32, 12), plots=4)
        owner.config.loss.waveform_start_step = owner.config.loss.flow_endpoint_start_step = owner.global_step + 100
        original, physical = _reference(owner)
        previews = owner.monitor.preview.call_args_list
        owner.monitor = Mock()
        with patch.object(fast, 'atomic_json'), patch.object(
                owner.teacher, 'forward', wraps=owner.teacher.forward) as teacher:
            result = fast.validate_aco(owner)
        self.assertTrue(any(call.args[0]['frame_mask'].shape[0] > 1 for call in teacher.call_args_list))
        self.assertEqual(set(original[0]), set(result['losses']))
        self.assertEqual([call.args for call in owner.monitor.preview.call_args_list],
                         [(i, owner.global_step) for i in range(4)])
        for actual, expected in zip(owner.monitor.preview.call_args_list, previews, strict=True):
            # GT 必须逐样点一致。批量 CUDA 前向的浮点尾差经 PC-NSF 多层卷积
            # 放大，合成侧同时检查峰值绝对误差与整窗相对能量，避免过零点误判。
            torch.testing.assert_close(actual.kwargs['gt'], expected.kwargs['gt'], atol=0., rtol=0.)
            torch.testing.assert_close(actual.kwargs['image'], expected.kwargs['image'], atol=1e-5, rtol=1e-5)
            for key in ('aux', 'diff'):
                reference = expected.kwargs[key]
                delta = actual.kwargs[key] - reference
                self.assertLess(float(delta.abs().max()), 1e-3)
                self.assertLess(float(delta.norm() / reference.norm().clamp_min(1e-8)), .005)
        for actual, expected in zip(result['physical_samples'], physical, strict=True):
            self.assertIsNone(actual['waveform_loss_support'])
            self.assertEqual(actual['waveform']['metric_counts'], expected['waveform']['metric_counts'])
        self.assertTrue(result['physical_metrics']['prediction_waveform_available'])

    def test_failed_validation_restores_training_and_does_not_publish(self):
        owner = _owner((23, 19))
        # 故障发生在 CPU 统计阶段，确保 GPU 已换入 EMA 并实际消费过全局 RNG。
        owner.valid[1]['state_weight'][2, 2] = -1.
        weights, rng = deepcopy(owner.model.state_dict()), _capture_rng(owner.device)
        torch.set_num_threads(2)
        with patch.object(fast, 'atomic_json') as save, self.assertRaisesRegex(ValueError, 'state_weight'):
            fast.validate_aco(owner)
        self._check_restored(owner, weights, rng, 2)
        save.assert_not_called()
        owner.monitor.scalars.assert_not_called()

    def test_bf16_process_worker_matches_two_independent_steps(self):
        # 小批显式走全集使用的 spawn 序列化分支，验证 worker 没有接收 CUDA 模型，
        # 同一组重复换 step 和 microbatch 时也不能复用上一次的声源或终点。
        from concurrent.futures import ProcessPoolExecutor
        import multiprocessing

        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            self.skipTest('需要支持 BF16 的真实 CUDA')
        owner = _owner((63, 27, 48), precision='bf16')
        owner.valid[1]['audio_frame_mask'][8:12] = False
        owner.config.loss.waveform = 0.
        endpoints = []
        for step, sequence in ((17, 41), (18, 43)):
            owner.step, owner.microbatch = step, sequence
            original, physics = _reference(owner)
            pool = ProcessPoolExecutor(max_workers=2, initializer=fast._cpu_init,
                                       mp_context=multiprocessing.get_context('spawn'))
            with patch.object(fast, '_pool', return_value=pool), patch.object(fast, 'atomic_json'):
                result = fast.validate_aco(owner)
            self.assertEqual(set(result['losses']), set().union(*(row.keys() for row in original)))
            for key, actual in result['losses'].items():
                expected = sum(row.get(key, 0.) for row in original) / len(original)
                self.assertAlmostEqual(actual, expected, delta=.002, msg=key)
            for actual, expected in zip(result['physical_samples'], physics, strict=True):
                self.assertEqual(actual['waveform_loss_support'], expected['waveform_loss_support'])
                self.assertEqual(actual['waveform']['gt'], expected['waveform']['gt'])
                self.assertEqual(actual['waveform']['paired_counts'], expected['waveform']['paired_counts'])
            endpoints.append(result['losses']['flow_endpoint'])
        self.assertNotEqual(*endpoints)


if __name__ == '__main__':
    unittest.main()
