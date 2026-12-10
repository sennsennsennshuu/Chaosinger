"""G.2/G.4 专项 CPU 门禁：真实数据接口、掩码、预算、worker 和原生输出裁除。

夹具只保存在内存，不加载外部分析器/声码器，不接触 GPU、v2 或任何数据缓存。
多 worker 使用 Windows spawn，显式验证旧 parent epoch 无法覆盖索引内的 epoch。
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from basics.config import Config, ModelConfig, project_path
from basics.contract import STATE_DIM, STATE_INDEX, neutral_state_values
from inference.native import Singer
from inference.native_score import ScorePlan, plan_score
from modules.neural.model import ResidualFlow as OriginalFlow
from modules.neural.split import AcousticSinger, VarianceSinger
from preprocessing.v3_cache import validate_tables
from training.context import (ContextSettings, loss_frame_mask, loss_token_mask,
                              prepend_context, readonly_target)
from training.physical_objective import supervised_objectives, oral_gain_decoupling_loss
from training.runner import Trainer
from training.v3_data import V3Dataset, FrameBatchSampler, collate_v3
from training.waveform_training import coupled_waveform_objectives, choose_window, window_context


TABLES = validate_tables({'vocabulary': {'<pad>': 0, 'test:a': 1, 'test:b': 2, 'AP': 3, 'SP': 4},
    'speakers': {'s0': 0, 's1': 1}, 'languages': {'test': 0}})


def short_config(task='variance'):
    """纯 CPU 内部小结构，保留所有状态/注意力/Flow 参数路径，不写正式配置。"""
    config = Config(task=task)
    config.audio['num_mels'] = 8
    config.model = ModelConfig(hidden_size=16, num_heads=2, encoder_layers=1, state_layers=1,
        phonator_layers=1, flow_layers=1, kernel_size=3, state_stride=1,
        dropout=0., drop_path_rate=0., gradient_checkpointing=False)
    config.training.device = 'cpu'
    config.training.context_prob_zero = 0.
    config.training.context_neighbor_prob = 1.
    config.training.aco_state_jitter_std_min = config.training.aco_state_jitter_std_max = 0.
    config.training.pin_memory = False
    return config


def arrays(frames=96, speaker=0, marker=.1):
    """构造完整读取字段，音频与每个标签时轴使用同一 hop 网格。"""
    rate, hop = 44100, 512
    mapping = np.where(np.arange(frames) < frames // 2, 1, 2).astype(np.int64)
    state = np.broadcast_to(np.asarray(neutral_state_values(), np.float32), (frames, STATE_DIM)).copy()
    state[:, 0] = 2. * 220. / 4000. - 1.
    state[:, 4] = 1.
    return {'tokens': np.array([1, 2], np.int64), 'mel2ph': mapping,
        'speaker_id': np.asarray(speaker, np.int64), 'language_id': np.asarray(0, np.int64),
        'sample_rate': np.asarray(rate, np.int64), 'hop_size': np.asarray(hop, np.int64),
        'frame_mask': np.ones(frames, bool), 'audio_frame_mask': np.ones(frames, bool),
        'token_mask': np.ones(2, bool), 'token_durations': np.bincount(mapping)[1:].astype(np.int64),
        'note_midi': np.full(frames, 57., np.float32), 'note_rest': np.zeros(frames, bool),
        'note_phase': np.linspace(.08, .98, frames, dtype=np.float32),
        'phone_phase': np.linspace(.03, .99, frames, dtype=np.float32),
        'note_duration': np.full(frames, frames * hop / rate, np.float32),
        'note_id': np.full(frames, 12, np.int64), 'phone_mask': np.ones(frames, bool),
        'note_mask': np.ones(frames, bool), 'f0_mask': np.ones(frames, bool),
        'mel': np.full((frames, 8), marker, np.float32), 'f0': np.full(frames, 220., np.float32),
        'voiced': np.ones(frames, bool), 'macro_env': np.full((frames, 12), marker, np.float32),
        'waveform': np.full(frames * hop, marker, np.float32),
        'oral_polarity': np.zeros((frames, 4), np.int64),
        'physical_targets': state, 'physical_weights': np.ones((frames, STATE_DIM), np.float32),
        'oral_polarity_mask': np.ones((frames, 4), bool), 'macro_mask': np.ones((frames, 12), bool)}


class MemoryReader:
    """满足 FrozenFeatureReader 的消费接口；可被 Windows worker 安全 pickle。"""
    def __init__(self, stage='pretrain'):
        self.path = project_path('test/context_memory_manifest.json')
        self.entries, self.data = [], {}
        for uid, split, speaker, dataset, frames, marker in (
                ('a0', 'train', 0, 'A', 280, .11), ('a1', 'train', 0, 'A', 97, .22),
                ('a2', 'train', 0, 'A', 135, .33), ('b0', 'train', 0, 'B', 91, .44),
                ('c0', 'train', 1, 'A', 93, .55), ('valid0', 'valid', 0, 'A', 95, .66)):
            self.entries.append({'uid': uid, 'split': split, 'num_frames': frames, 'sha256': uid * 16,
                'dataset_name': dataset, 'label_mode': 'full_label', 'quality_tier': 'standard',
                'stages': ['pretrain', 'finetune'], 'speaker_id': speaker, 'prev_uid': None,
                'source_audio': dataset + '.wav', 'source_start_s': 4., 'source_end_s': 7.})
            self.data[uid] = arrays(frames, speaker, marker)
        self.entries[0].update(source_start_s=0., source_end_s=3.9)
        self.entries[1]['prev_uid'] = 'a0'
        self.manifest = {'complete': True, 'tables': deepcopy(TABLES), 'dataset_stage': stage,
                         'binding_sha256': 'memory_context_fixture'}
        self.identity = 'memory_context_fixture'

    def __getitem__(self, uid):
        return self.data[uid]


def dataset(config=None, *, split='train', reader=None, stage='pretrain'):
    reader = MemoryReader(stage) if reader is None else reader
    return V3Dataset('test/context_memory_manifest.json', reader=reader, split=split,
                     stage=stage, config=short_config() if config is None else config)


def trainer_fixture(config):
    """为内存专项测试显式补齐当前 Trainer 的生命周期与运行设备字段。

    仅绕过真实缓存、教师/声码器和磁盘目录绑定；loader、训练图、优化器、
    EMA、保存/恢复和清理仍调用正式方法。模型及 EMA 分组在模型创建后初始化。
    """
    owner = object.__new__(Trainer)
    owner.config, owner.engineering = config, True
    owner.rank = owner.local_rank = 0
    owner.world_size, owner.distributed, owner.owns_group = 1, False, False
    owner.device = torch.device('cpu')
    owner.ema_device = owner._device(config.training.ema_device)
    # 对齐 Trainer.__init__，确保缓存 loader 可首次创建且异常清理不会掩盖根因。
    owner.train_loader = None
    owner.old_threads, owner.old_matmul_precision = torch.get_num_threads(), None
    owner.closed = False
    owner.lock = owner.monitor = owner.writer = None
    return owner


def assert_tensor_tree(test, left, right):
    """逐字段精确验证，不用损失接近替代确定性恢复。"""
    test.assertEqual(set(left), set(right))
    for name, value in left.items():
        if isinstance(value, torch.Tensor):
            test.assertTrue(torch.equal(value, right[name]), name)
        else:
            test.assertEqual(value, right[name], name)


class ContextDataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_neighbor_sp_phase_and_target_are_exact_and_masks_cover_only_target(self):
        data = dataset()
        target = data._read_item(1)
        out = data[(3, 1)]
        offset = int(out['context_frames'])
        self.assertGreater(offset, 0)
        self.assertTrue(out['frame_mask'][:offset].all())
        self.assertFalse(out['loss_frame_mask'][:offset].any())
        self.assertTrue(out['loss_frame_mask'][offset:].all())
        prefix_tokens = out['tokens'].shape[0] - target['tokens'].shape[0]
        self.assertFalse(out['loss_token_mask'][:prefix_tokens].any())
        self.assertTrue(out['loss_token_mask'][prefix_tokens:].all())
        for name in ('note_phase', 'phone_phase', 'note_duration', 'note_id', 'mel',
                     'state_target', 'state_weight', 'f0', 'voiced', 'macro_env'):
            self.assertTrue(torch.equal(out[name][offset:], target[name]), name)
        self.assertTrue(torch.equal(out['waveform'][offset * 512:], target['waveform']))
        self.assertTrue(torch.equal(out['mel2ph'][offset:], target['mel2ph'] + prefix_tokens))
        sp = out['tokens'].eq(TABLES['vocabulary']['SP']).nonzero()[0, 0] + 1
        sp_mask = out['mel2ph'] == sp
        gap = int(sp_mask.sum())
        self.assertGreaterEqual(gap * 512 / 44100, .15 - 512 / 44100)
        self.assertLessEqual(gap * 512 / 44100, .30 + 512 / 44100)
        self.assertTrue(out['note_rest'][sp_mask].all())
        self.assertEqual(out['f0'][sp_mask].abs().sum().item(), 0.)
        self.assertFalse(out['voiced'][sp_mask].any())
        self.assertTrue((out['state'][sp_mask, STATE_INDEX['voiced']] == -1.).all())
        self.assertTrue((out['state'][sp_mask, 10:18] == -1.).all())
        from modules.neural.oral_gain import MEL_LOG_FLOOR
        self.assertTrue((out['mel'][sp_mask] == MEL_LOG_FLOOR).all())
        for frame in torch.nonzero(sp_mask)[:, 0].tolist():
            self.assertEqual(out['waveform'][frame * 512:(frame + 1) * 512].abs().sum().item(), 0.)
        self.assertGreaterEqual((offset - gap) * 512 / 44100, 2. - 512 / 44100)

    def test_train_pool_never_crosses_speaker_dataset_or_holdout(self):
        data = dataset()
        for index in (3, 4):
            self.assertEqual(int(data[(1, index)]['context_frames']), 0)
        data.entries[1]['prev_uid'] = 'valid0'
        for epoch in range(7):
            out = data[(epoch, 1)]
            prefix = out['mel'][:int(out['context_frames'])]
            values = prefix[prefix > -1.].unique().tolist()
            self.assertTrue(all(any(abs(value - marker) < 1.e-6 for marker in (.11, .33)) for value in values))
        data.entries[1]['prev_uid'] = 'c0'
        out = data[(1, 1)]
        self.assertFalse(torch.isclose(out['mel'][:int(out['context_frames'])], torch.tensor(.55)).any())

    def test_split_zero_probability_global_sp_and_standard_finetune(self):
        config = short_config()
        config.training.context_prob_zero = 1.
        train = dataset(config)
        self.assertEqual(train.lengths, train.budget_lengths)
        self.assertEqual(int(train[(12, 1)]['context_frames']), 0)
        valid = dataset(split='valid')
        self.assertEqual(int(valid[(9, 0)]['context_frames']), 0)
        self.assertEqual(valid.lengths, valid.budget_lengths)
        fine = dataset(stage='finetune')
        self.assertEqual(fine.stage, 'finetune')
        self.assertTrue(all(entry['quality_tier'] == 'standard' for entry in fine.entries))
        reader = MemoryReader()
        reader.manifest['tables']['vocabulary'].pop('SP')
        with self.assertRaises(ValueError):
            dataset(reader=reader)

    def test_budget_includes_worst_case_prefix_and_padding(self):
        data = dataset()
        maximum = max(data.budget_lengths) * 2
        sampler = FrameBatchSampler(data.budget_lengths, maximum, 3, 42, epoch_indices=True)
        self.assertGreater(data.budget_lengths[1], data.lengths[1])
        for indices in sampler:
            batch = collate_v3([data[index] for index in indices])
            self.assertLessEqual(batch['frame_mask'].numel(), maximum)
            self.assertFalse((batch['loss_frame_mask'] & ~batch['frame_mask']).any())
            self.assertFalse((batch['loss_token_mask'] & batch['tokens'].eq(0)).any())
        with self.assertRaises(ValueError):
            FrameBatchSampler(data.budget_lengths, min(data.lengths), 1, 42)

    def test_epoch_index_overrides_parent_and_does_not_consume_global_rng(self):
        data = dataset()
        before = torch.get_rng_state().clone()
        first = data[(5, 1)]
        data.set_epoch(99)
        assert_tensor_tree(self, first, data[(5, 1)])
        self.assertTrue(torch.equal(before, torch.get_rng_state()))
        self.assertTrue(any(not torch.equal(first['mel'], data[(epoch, 1)]['mel'])
                            for epoch in range(6, 12)))
        sampler = FrameBatchSampler(data.budget_lengths, 2000, 1, 123, epoch_indices=True)
        sampler.commit()
        state = sampler.state_dict()
        restored = FrameBatchSampler(data.budget_lengths, 2000, 1, 123, epoch_indices=True)
        restored.load_state_dict(state)
        self.assertEqual(list(sampler), list(restored))
        broken = deepcopy(state)
        broken['epoch_indices'] = False
        with self.assertRaises(ValueError):
            restored.load_state_dict(broken)

    def test_runner_loader_spawn_workers_prefetch_restore_and_next_epoch(self):
        config = short_config()
        config.training.num_workers = 2
        config.training.prefetch_factor = 2
        data = dataset(config)
        sampler = FrameBatchSampler(data.budget_lengths, 2000, 1, 35, epoch_indices=True)
        owner = trainer_fixture(config)
        owner.train, owner.sampler = data, sampler
        try:
            loader = owner._loader()
            # 在正式 loader 同步 epoch 后故意改错 parent，spawn 的副本也持有 99；
            # 每个样本仍须按采样索引里的 epoch 生成上下文，不能读这个过期字段。
            data.set_epoch(99)
            first_indices = next(iter(sampler))
            iterator = iter(loader)
            self.assertEqual(iterator._num_workers, 2)
            self.assertEqual(loader.prefetch_factor, 2)
            self.assertTrue(loader.persistent_workers)
            workers = tuple(iterator._workers)
            pids = tuple(worker.pid for worker in workers)
            self.assertEqual(len(set(pids)), 2)
            self.assertNotIn(None, pids)
            first = next(iterator)
            assert_tensor_tree(self, collate_v3([data[index] for index in first_indices]), first)
            sampler.commit()
            checkpoint = deepcopy(sampler.state_dict())
            expected = [collate_v3([data[index] for index in indices]) for indices in sampler]

            # 保留尚未消费的预取批次并重置 iterator，验证恢复真正丢弃旧队列，
            # 同时复用缓存的 loader 与同一组进程，不以重建 worker 规避游标问题。
            sampler.load_state_dict(checkpoint)
            self.assertIs(owner._loader(), loader)
            iterator = iter(loader)
            self.assertEqual(tuple(worker.pid for worker in iterator._workers), pids)
            self.assertTrue(all(worker.is_alive() for worker in workers))
            for planned in expected:
                assert_tensor_tree(self, planned, next(iterator))
                sampler.commit()
            with self.assertRaises(StopIteration):
                next(iterator)
            self.assertEqual((sampler.epoch, sampler.cursor), (0, 1 + len(expected)))

            sampler.next_epoch()
            self.assertEqual(sampler.epoch, 1)
            self.assertIs(owner._loader(), loader)
            iterator = iter(loader)
            self.assertEqual(tuple(worker.pid for worker in iterator._workers), pids)
            self.assertTrue(all(worker.is_alive() for worker in workers))
            expected = [collate_v3([data[index] for index in indices]) for indices in sampler]
            for planned in expected:
                assert_tensor_tree(self, planned, next(iterator))
                sampler.commit()
            with self.assertRaises(StopIteration):
                next(iterator)
            self.assertEqual((sampler.epoch, sampler.cursor), (1, len(expected)))
        finally:
            # 只在整个生命周期结束时调用正式清理，避免返回已关闭 iterator 的缓存 loader。
            owner.close()
        self.assertTrue(all(not worker.is_alive() for worker in workers))
        self.assertEqual(owner.cleanup_errors, [])


class ContextObjectiveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def target(self):
        data = dataset()
        return collate_v3([data[(2, 1)]])

    def test_var_all_direct_losses_zero_on_prefix_tokens_frames_and_polarity(self):
        batch = self.target()
        frame, token = batch['loss_frame_mask'], batch['loss_token_mask']
        out = {'state': torch.full_like(batch['state'], .4, requires_grad=True),
            'voiced_logits': torch.ones_like(batch['f0'], requires_grad=True),
            'oral_polarity_logits': torch.randn(*batch['oral_polarity'].shape, 3, requires_grad=True),
            'log_duration': torch.zeros_like(batch['tokens'], dtype=torch.float32, requires_grad=True)}
        batch['state_target'][~frame] = float('nan')
        terms = supervised_objectives(out, batch, short_config())
        terms['total'].backward()
        for name in ('state', 'voiced_logits', 'oral_polarity_logits'):
            self.assertEqual(out[name].grad[~frame].abs().sum().item(), 0., name)
            self.assertTrue(torch.isfinite(out[name].grad).all(), name)
        self.assertEqual(out['log_duration'].grad[~token].abs().sum().item(), 0.)
        self.assertGreater(out['state'].grad[frame].abs().sum().item(), 0.)

    def test_acoustic_coarse_macro_and_pair_gain_prefix_have_no_direct_gradient(self):
        batch = self.target()
        frame = batch['loss_frame_mask']
        out = {'state': batch['state'], 'mel': torch.ones_like(batch['mel'], requires_grad=True),
            'macro_env': torch.ones_like(batch['macro_env'], requires_grad=True)}
        batch['mel'][~frame] = float('nan')
        batch['macro_env'][~frame] = float('nan')
        terms = supervised_objectives(out, batch, short_config('acoustic'))
        terms['total'].backward()
        for name in ('mel', 'macro_env'):
            self.assertEqual(out[name].grad[~frame].abs().sum().item(), 0.)
            self.assertTrue(torch.isfinite(out[name].grad).all())
        paired = torch.ones_like(batch['mel'], requires_grad=True)
        out = {'mel': torch.zeros_like(paired), 'oral_gain': {'mel': paired,
            'weight': torch.ones_like(batch['f0']), 'log_gain': paired.new_full((1, 1, 1), .1)}}
        oral_gain_decoupling_loss(out, batch).backward()
        self.assertEqual(paired.grad[~frame].abs().sum().item(), 0.)
        self.assertGreater(paired.grad[frame].abs().sum().item(), 0.)

    def test_flow_full_attention_mask_direct_output_grad_and_indirect_context_grad(self):
        config = short_config('acoustic')
        model = AcousticSinger(config, 5, 2, 1)
        original = OriginalFlow(config.model, 8)
        self.assertEqual({name: value.shape for name, value in original.state_dict().items()},
                         {name: value.shape for name, value in model.flow.state_dict().items()})
        full = torch.ones(1, 12, dtype=torch.bool)
        supervised = full.clone()
        supervised[:, :6] = False
        hidden = torch.randn(1, 12, 16, requires_grad=True)
        coarse = torch.randn(1, 12, 8, requires_grad=True)
        target = torch.randn_like(coarse)
        target[:, :6] = float('nan')
        code = torch.zeros(1, 12, 32)
        with patch.object(model.flow, 'velocity', wraps=model.flow.velocity) as velocity:
            result = model.flow.training_loss(target, coarse, hidden, code, full,
                loss_mask=supervised, return_components=True)
        self.assertTrue(torch.equal(velocity.call_args.args[-1], full))
        result['predicted_velocity'].retain_grad()
        result['loss'].backward()
        self.assertEqual(result['predicted_velocity'].grad[:, :6].abs().sum().item(), 0.)
        self.assertGreater(hidden.grad[:, :6].abs().sum().item(), 0.)
        self.assertGreater(hidden.grad[:, 6:].abs().sum().item(), 0.)

    def test_real_var_attention_reads_context_while_prefix_output_has_no_supervision(self):
        config = short_config()
        model = VarianceSinger(config, 5, 2, 1).eval()
        data = dataset(config)
        batch = collate_v3([data[(2, 1)]])
        cut = int(batch['context_frames'][0])
        # 本测试只关注模型条件影响，不以前文 embedding 梯度要求为零。
        with torch.no_grad():
            first = model(batch)['state'][:, cut:]
            other = {**batch, 'note_midi': batch['note_midi'].clone()}
            other['note_midi'][:, :cut] = 72.
            second = model(other)['state'][:, cut:]
        self.assertGreater((first - second).abs().max().item(), 1.e-7)

    def test_waveform_endpoint_and_contact_never_supervise_or_crop_prefix(self):
        config = short_config('acoustic')
        config.loss.waveform_start_step = config.loss.flow_endpoint_start_step = 0
        config.loss.waveform_warmup_steps = config.loss.flow_endpoint_warmup_steps = 1
        batch = self.target()
        cut = int(batch['context_frames'][0])
        length = batch['frame_mask'].shape[1]
        predicted = torch.full((1, length, 8), .4, requires_grad=True)
        parameters = torch.ones((1, length, 12), requires_grad=True)
        captured = {}
        class Flow:
            def endpoint(self, coarse, hidden, code, mask, noise, steps):
                captured['mask'] = mask.clone()
                return predicted
        model = SimpleNamespace(flow=Flow(), wave_source=object())
        vocoder = SimpleNamespace(generator=SimpleNamespace(upp=512,
            source_phase=lambda f0: f0.new_zeros(1, 1, f0.shape[1] * 512)))
        out = {'mel': predicted, 'coarse_normalized_mel': predicted,
            'flow_hidden': torch.zeros(1, length, 16), 'code': batch['state'],
            'f0': batch['f0'], 'voiced': batch['voiced'], 'source_filter': parameters}
        def render(vocoder, source, params, mel, f0, voiced, mask, noise, **kwargs):
            captured['render_frames'] = mel.shape[1]
            return mel.mean(-1).repeat_interleave(512, -1) + params[..., 0].repeat_interleave(512, -1) * .01
        def waveform(prediction, target, f0, voiced, mask, **kwargs):
            captured['target'] = target.clone()
            return {'wave_stft': (prediction - target).abs().mean()}
        visible = loss_frame_mask(batch)
        index, start, end = choose_window(visible, config, 0)
        first, last = window_context(visible[index], start, end)
        self.assertGreaterEqual(first, cut)
        with patch('training.waveform_training.render_acoustic_waveform', side_effect=render), \
                patch('training.waveform_training.waveform_objectives', side_effect=waveform):
            terms = coupled_waveform_objectives(model, out, batch, config, vocoder, 0)
        self.assertTrue(torch.equal(captured['mask'], batch['frame_mask']))
        self.assertLessEqual(captured['render_frames'], length - cut)
        self.assertTrue(torch.equal(captured['target'], batch['waveform'][:, start * 512:end * 512]))
        terms['total'].backward()
        self.assertEqual(predicted.grad[:, :cut].abs().sum().item(), 0.)
        self.assertEqual(parameters.grad[:, :cut].abs().sum().item(), 0.)
        self.assertGreater(predicted.grad[:, cut:].abs().sum().item(), 0.)
        self.assertGreater(parameters.grad[:, cut:].abs().sum().item(), 0.)


class DurationModel:
    """无需神经权重即可测试正式谱面规划接口。"""
    def predict_durations(self, tokens, *args, **kwargs):
        return torch.ones_like(tokens, dtype=torch.float32)


class ContextNativeTests(unittest.TestCase):
    def test_prev_score_enters_model_and_output_frame_token_audio_are_cropped(self):
        config = short_config()
        score = {'schema_version': 3, 'speaker': 's0', 'language': 'test',
            'notes': [{'midi': 57, 'duration': .8, 'phonemes': ['a']}]}
        previous = {**score, 'notes': [{'midi': 60, 'duration': 3., 'phonemes': ['b'], 'vowel_index': 0}]}
        singer = object.__new__(Singer)
        singer.config, singer.device = config, torch.device('cpu')
        singer.v_payload = {**TABLES, 'step': 1}
        singer.a_payload = {'step': 1}
        class Var(DurationModel):
            def infer(self, batch, overrides):
                self.seen = batch
                frames = batch['frame_mask'].shape[1]
                tokens = batch['tokens'].shape[1]
                return {'state': torch.zeros(1, frames, 32), 'condition_state': torch.zeros(1, frames, 32),
                    'f0': torch.full((1, frames), 220.), 'voiced': batch['frame_mask'],
                    'durations': torch.ones(1, tokens), 'log_duration': torch.ones(1, tokens)}
        class Aco:
            wave_source = object()
            def render_external(self, batch, f0, voiced, state, **kwargs):
                self.seen = batch
                frames = f0.shape[1]
                return {'mel': torch.zeros(1, frames, 8), 'source_filter': torch.zeros(1, frames, 12),
                    'macro_pos_env': torch.zeros(1, frames, 4), 'macro_neg_env': torch.zeros(1, frames, 4),
                    'macro_rms_env': torch.zeros(1, frames, 4), 'f0': f0, 'voiced': voiced}
        singer.variance, singer.acoustic = Var(), Aco()
        singer.vocoder = SimpleNamespace(generator=SimpleNamespace(upp=512))
        def render(vocoder, source, params, mel, *args):
            return torch.arange(mel.shape[1] * 512, dtype=torch.float32)[None]
        target_plan = plan_score(score, DurationModel(), config, TABLES['vocabulary'],
                                 TABLES['speakers'], TABLES['languages'])
        with patch('modules.neural.acoustic_waveform.render_acoustic_waveform', side_effect=render):
            audio, report, state = singer.synthesize(score, prev_score=previous, context_seconds=2.5)
        prefix = report['context_frames']
        self.assertGreater(prefix, 0)
        self.assertEqual(audio.shape, (target_plan.samples,))
        self.assertEqual(audio[0], prefix * 512)
        self.assertEqual(state['state'].shape[0], target_plan.batch['frame_mask'].shape[1])
        self.assertEqual(state['durations'].shape[0], target_plan.batch['tokens'].shape[1])
        self.assertTrue(torch.equal(singer.variance.seen['phone_phase'][:, prefix:], target_plan.batch['phone_phase']))
        self.assertTrue(torch.equal(singer.variance.seen['note_phase'][:, prefix:], target_plan.batch['note_phase']))
        self.assertEqual(singer.acoustic.seen['frame_mask'].shape[1], report['model_frames'])


class ContextRunnerWiringTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_real_training_graph_passes_separate_flow_loss_mask_and_microbatch_seed(self):
        from training.runner import _TrainingGraph
        config = short_config('acoustic')
        batch = collate_v3([dataset(config)[(3, 1)]])
        owner = trainer_fixture(config)
        self.addCleanup(owner.close)
        owner.step, owner.microbatch = 0, 7
        owner.teacher = owner.vocoder = None
        owner.model = AcousticSinger(config, 5, 2, 1).train()
        owner.graph = _TrainingGraph(owner)
        owner.wrapped = owner.graph
        owner._configure_training_execution()
        def coupled(model, output, actual, *args, **kwargs):
            self.assertIs(actual, batch)
            self.assertEqual(kwargs['sample_sequence'], 7)
            return {'total': output['mel'].sum() * 0.}
        with patch.object(owner.model.flow, 'training_loss', wraps=owner.model.flow.training_loss) as flow, \
                patch('training.runner.coupled_waveform_objectives', side_effect=coupled):
            terms, out = owner.loss(batch)
        self.assertTrue(torch.equal(flow.call_args.args[-1], batch['frame_mask']))
        self.assertTrue(torch.equal(flow.call_args.kwargs['loss_mask'],
            loss_frame_mask(batch) & batch['audio_frame_mask']))
        self.assertGreater(flow.call_args.args[-1].sum().item(), flow.call_args.kwargs['loss_mask'].sum().item())
        terms['total'].backward()
        self.assertGreater(owner.model.mel.weight.grad.abs().sum().item(), 0.)

    def test_real_runner_optimizer_ema_rng_resume_across_epoch_with_two_workers(self):
        """实际 run/save/restore 三次更新；只替换磁盘提交，不替换训练或恢复逻辑。"""
        import random
        from training.runner import _TrainingGraph
        from training.optimizers import build_optimizer
        from utils.checkpoint import cpu_tree
        config = short_config('acoustic')
        t = config.training
        t.num_workers, t.prefetch_factor = 2, 2
        t.precision = 'fp32'
        t.max_steps = 4
        t.max_batch_size, t.max_batch_frames = 1, 2000
        t.accumulate_grad_batches = 2
        t.output_dir = 'artifacts/context_in_memory_only'
        t.log_every = t.save_every = t.validate_every = 100
        t.aco_state_jitter_std_min, t.aco_state_jitter_std_max = .01, .02
        t.oral_gain_probability = 1.
        config.loss.waveform = config.loss.flow_endpoint = 0.
        config.loss.flow_endpoint_start_step = 100
        config.loss.flow_start_step, config.loss.flow_warmup_steps = 0, 1
        config.model.dropout = config.model.drop_path_rate = .1

        def build():
            random.seed(t.seed)
            np.random.seed(t.seed)
            torch.manual_seed(t.seed)
            owner = trainer_fixture(deepcopy(config))
            self.addCleanup(owner.close)
            owner.train = dataset(owner.config)
            owner.model = AcousticSinger(owner.config, 5, 2, 1).train()
            owner.optimizer = build_optimizer(owner.model, owner.config)
            owner.sampler = FrameBatchSampler(owner.train.budget_lengths, t.max_batch_frames,
                t.max_batch_size, t.seed, epoch_indices=True)
            owner.step = owner.microbatch = owner.ema_updates = 0
            owner.last_saved_step = None
            owner.teacher = owner.vocoder = owner.teacher_identity = owner.initialization = None
            owner.data_identity, owner.code_identity = owner.train.identity, 'in_memory_context_runner'
            # 与正式初始化一致：独立复制 EMA 张量，并缓存当前模型/EMA 的分组引用。
            # restore 会替换 EMA 张量并重建分组，后续更新必须落在恢复后的新张量上。
            owner.ema = {name: value.detach().to(owner.ema_device, copy=True)
                         for name, value in owner.model.state_dict().items()}
            owner._initialize_ema_groups()
            owner.optimizer.zero_grad(set_to_none=True)
            owner.graph = _TrainingGraph(owner)
            owner.wrapped = owner.graph
            owner._configure_training_execution()
            owner.saved = []
            # 锁与真实磁盘提交由原训练集成门禁负责；本测试不写测试范围外的文件。
            owner._assert_output_binding = lambda: None
            owner.manager = SimpleNamespace(save=lambda payload: owner.saved.append(cpu_tree(payload)))
            return owner

        baseline = build()
        baseline.run(steps=3)
        self.assertEqual(baseline.cleanup_errors, [])
        self.assertEqual(baseline.ema_updates, 3)
        expected = baseline.saved[-1]
        first = build()
        first.run(steps=2)
        self.assertEqual(first.cleanup_errors, [])
        checkpoint = first.saved[-1]
        self.assertEqual((first.sampler.epoch, first.sampler.cursor), (0, 4))
        resumed = build()
        resumed.restore('test/in_memory_checkpoint', payload=checkpoint)
        resumed.run(steps=1)
        self.assertEqual(resumed.cleanup_errors, [])
        actual = resumed.saved[-1]
        self.assertEqual((resumed.sampler.epoch, resumed.sampler.cursor), (1, 1))

        def equal(left, right, path):
            self.assertIs(type(left), type(right), path)
            if isinstance(left, torch.Tensor):
                self.assertTrue(torch.equal(left, right), path)
            elif isinstance(left, dict):
                self.assertEqual(set(left), set(right), path)
                for key in left:
                    equal(left[key], right[key], path + '/' + str(key))
            elif isinstance(left, (list, tuple)):
                self.assertEqual(len(left), len(right), path)
                for index, (a, b) in enumerate(zip(left, right)):
                    equal(a, b, path + '/' + str(index))
            else:
                self.assertEqual(left, right, path)
        for name in ('model', 'optimizer', 'ema', 'ema_updates', 'schedule', 'step', 'microbatch', 'rank_states'):
            equal(expected[name], actual[name], name)

    def test_loss_masks_reject_broadcast_and_wrong_dtype(self):
        batch = collate_v3([dataset()[(1, 1)]])
        for invalid in (torch.ones(1, dtype=torch.bool), torch.ones_like(batch['frame_mask'], dtype=torch.float32)):
            with self.assertRaises(ValueError):
                loss_frame_mask({**batch, 'loss_frame_mask': invalid})
        with self.assertRaises(ValueError):
            loss_token_mask({**batch, 'loss_token_mask': torch.ones(1, dtype=torch.bool)})

    def test_native_context_validates_identity_duration_and_preserves_physical_edits(self):
        config = short_config()
        singer = object.__new__(Singer)
        singer.config, singer.v_payload = config, TABLES
        score = {'schema_version': 3, 'speaker': 's0', 'language': 'test',
            'state': {'jaw_lip_aperture': .6},
            'notes': [{'midi': 57, 'duration': .7, 'phonemes': ['a']}]}
        previous = {**score, 'state': {'jaw_lip_aperture': -.7}}
        def plan(source):
            return plan_score(source, DurationModel(), config, TABLES['vocabulary'],
                              TABLES['speakers'], TABLES['languages'])
        target, source = plan(score), plan(previous)
        merged, cut = singer._prepend_previous(target, source, context_seconds=2.)
        axis = STATE_INDEX['jaw_lip_aperture']
        self.assertTrue((merged.overrides['state'][0, :cut, axis] == -.7).all())
        self.assertTrue(torch.equal(merged.overrides['state'][:, cut:], target.overrides['state']))
        for seconds in (-1., 0., 1.9, 4.1, float('nan'), True):
            with self.assertRaises(ValueError):
                singer._prepend_previous(target, source, context_seconds=seconds)
        different = replace(source, batch={**source.batch, 'speaker_id': torch.ones(1, dtype=torch.long)})
        with self.assertRaises(ValueError):
            singer._prepend_previous(target, different, context_seconds=2.)


class ContextBoundaryTests(unittest.TestCase):
    """同音色跨语种和条目局部邻接阈值的负向门禁，全部只用内存夹具。"""

    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def multilingual_reader(self):
        """完整语言表中显式登记第二语言，音素 ID 可共享但句级语言条件不能串用。"""
        reader = MemoryReader()
        reader.manifest['tables']['languages']['other'] = 1
        for entry in reader.entries:
            entry['language_id'] = int(reader.data[entry['uid']]['language_id'])
        reader.entries[0]['language_id'] = 1
        reader.data['a0']['language_id'] = np.asarray(1, np.int64)
        return reader

    def test_language_pool_restricts_neighbor_and_random_fallback(self):
        for probability in (0., .7, 1.):
            with self.subTest(neighbor_probability=probability):
                config = short_config()
                config.training.context_neighbor_prob = probability
                data = dataset(config, reader=self.multilingual_reader())
                # a0 虽同歌手同 dataset 且被 prev_uid 指向，语言不同，必须跳过；
                # a2 才是该目标句唯一合法的同语言前窗候选。
                for epoch in range(4):
                    with patch('training.v3_data.prepend_context', wraps=prepend_context) as prepend:
                        result = data[(epoch, 1)]
                    self.assertEqual(prepend.call_args.args[1]['uid'], 'a2')
                    self.assertTrue(torch.equal(prepend.call_args.args[0]['language_id'],
                                                prepend.call_args.args[1]['language_id']))
                    self.assertGreater(int(result['context_frames']), 0)
                    self.assertEqual(int(result['language_id']), 0)

    def test_language_pool_empty_uses_zero_context_and_legacy_entries_read_feature_id(self):
        reader = self.multilingual_reader()
        reader.entries[2]['language_id'] = 1
        reader.data['a2']['language_id'] = np.asarray(1, np.int64)
        # 旧清单未保存 language_id 时，必须从特征读取，不能假定全为目标语言。
        for entry in reader.entries:
            entry.pop('language_id')
        data = dataset(reader=reader)
        self.assertEqual(data._group_keys[0][-1], 1)
        self.assertEqual(data._group_keys[1][-1], 0)
        self.assertEqual(data._group_keys[2][-1], 1)
        for epoch in range(4):
            result = data[(epoch, 1)]
            self.assertEqual(int(result['context_frames']), 0)
            self.assertTrue(torch.equal(result['loss_frame_mask'], result['frame_mask']))

    def test_prepend_context_explicitly_rejects_cross_language_without_mutating_inputs(self):
        data = dataset(reader=self.multilingual_reader())
        target, previous = data._read_item(1), data._read_item(0)
        before_target, before_previous = deepcopy(target), deepcopy(previous)
        with self.assertRaisesRegex(ValueError, '跨语言'):
            prepend_context(target, previous, frames=40, sp_frames=15,
                sp_token_id=TABLES['vocabulary']['SP'], hop_size=512, sample_rate=44100)
        assert_tensor_tree(self, target, before_target)
        assert_tensor_tree(self, previous, before_previous)

    def test_language_manifest_must_match_feature_and_frozen_language_table(self):
        reader = self.multilingual_reader()
        reader.entries[1]['language_id'] = 1
        data = dataset(reader=reader)
        with self.assertRaisesRegex(ValueError, 'language_id'):
            data[(0, 1)]
        for invalid in (9, True):
            reader = self.multilingual_reader()
            reader.entries[1]['language_id'] = invalid
            with self.subTest(language_id=invalid), self.assertRaisesRegex(ValueError, 'language_id'):
                dataset(reader=reader)

    def test_neighbor_gap_obeys_item_local_limit_and_configured_legacy_fallback(self):
        # 二进制可精确表示的边界避免将浮点舍入误差当作来源拓扑差异。
        for gap, limit, global_limit, expected in (
                (5., 6., .1, 'a0'), (2., 1., 9., 'a2'), (0., 0., 9., 'a0'),
                (.5, .5, .1, 'a0'), (.75, .5, 9., 'a2'),
                (1., None, 2., 'a0'), (2., None, 1., 'a2')):
            with self.subTest(gap=gap, item_limit=limit, config_limit=global_limit):
                config = short_config()
                config.analysis.neighbor_max_gap_seconds = global_limit
                reader = MemoryReader()
                reader.entries[0].update(source_start_s=0., source_end_s=1.,
                    source_record={'neighbor_max_gap_seconds': 0.})
                reader.entries[1].update(source_start_s=1. + gap, source_end_s=8.,
                    source_record={} if limit is None else {'neighbor_max_gap_seconds': limit})
                data = dataset(config, reader=reader)
                # 固定退路选择 a2，不能因为随机 fallback 恰好又抽中 a0 而伪通过。
                rng = SimpleNamespace(random=lambda: 0., randrange=lambda size: size - 1,
                                      uniform=lambda lower, upper: lower)
                with patch.object(ContextSettings, 'generator', return_value=rng), patch(
                        'training.v3_data.prepend_context', wraps=prepend_context) as prepend:
                    data[(2, 1)]
                self.assertEqual(prepend.call_args.args[1]['uid'], expected)
                expected_seconds = config.training.context_neighbor_min_seconds if expected == 'a0' else config.training.context_min_seconds
                self.assertEqual(prepend.call_args.kwargs['frames'], round(expected_seconds * 44100 / 512))

    def test_gap_limit_is_finite_nonnegative_and_bound_to_resume_identity(self):
        for invalid in (-1., float('nan'), float('inf'), True, '3'):
            reader = MemoryReader()
            reader.entries[1]['source_record'] = {'neighbor_max_gap_seconds': invalid}
            with self.subTest(limit=invalid), self.assertRaisesRegex(ValueError, 'neighbor_max_gap_seconds'):
                dataset(reader=reader)
        first, second = MemoryReader(), MemoryReader()
        first.entries[1]['source_record'] = {'neighbor_max_gap_seconds': 4.5}
        second.entries[1]['source_record'] = {'neighbor_max_gap_seconds': 5.}
        self.assertNotEqual(dataset(reader=first).identity, dataset(reader=second).identity)
        first, second = self.multilingual_reader(), self.multilingual_reader()
        second.entries[2]['language_id'] = 1
        second.data['a2']['language_id'] = np.asarray(1, np.int64)
        self.assertNotEqual(dataset(reader=first).identity, dataset(reader=second).identity)


if __name__ == '__main__':
    unittest.main()
