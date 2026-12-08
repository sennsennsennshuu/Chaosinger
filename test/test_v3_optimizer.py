"""v3 优化器专项门禁：真实参数分流、正式 meta 模型与本机小步更新。

小步更新只使用随机初始化的测试网络，绝不加载/修改既有权重或启动正式训练。
唯一正式 768d 模型只在 meta 设备实例化；参数分组使用与训练相同的构建器。
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
import math
import unittest

import torch
from torch import nn

from basics.config import Config, TrainingConfig, load_config
from modules.optimizer import AdamWConv1d, AdamWLinear, Muon, get_params_for_muon, mark_adamw
from modules.optimizer.chained_optimizer import ChainedOptimizer
from training.optimizers import (
    build_optimizer, learning_rate_for_update, optimizer_routing_report, validate_optimizer_state,
)
from utils.checkpoint import CheckpointError


class SmallOptimizerModel(nn.Module):
    """含易误判主干名称、多维归一化和完整输出头的真实可微测试网络。"""

    def __init__(self, width=16):
        super().__init__()
        self.embedding = nn.Embedding(32, width)
        self.norm = nn.LayerNorm((2, width // 2))
        # 这些内部投影故意含输出名称子串，必须保持 Muon，不能误排整个主干。
        self.pitch_condition_backbone = nn.Linear(width, width)
        self.mel_encoder_backbone = nn.Linear(width, width)
        self.flow = nn.Module()
        self.flow.decoder = nn.Linear(width, width)
        self.flow.output = mark_adamw(nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 3)))
        self.duration = mark_adamw(nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 1)))
        self.source_filter = mark_adamw(nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 12)))
        self.macro_env = AdamWLinear(width, 12)
        self.conv = nn.Conv1d(width, width, 3, padding=1)
        self.conv_head = AdamWConv1d(width, 1, 1)
        self.scalar = nn.Parameter(torch.tensor(1.))
        self.frozen_teacher = nn.Linear(width, width)
        self.frozen_teacher.requires_grad_(False)

    def forward(self, tokens):
        hidden = self.embedding(tokens)
        hidden = self.norm(hidden.unflatten(-1, (2, hidden.shape[-1] // 2))).flatten(-2)
        hidden = torch.tanh(self.pitch_condition_backbone(hidden) + self.mel_encoder_backbone(hidden))
        hidden = torch.tanh(self.flow.decoder(hidden) + self.conv(hidden.transpose(1, 2)).transpose(1, 2))
        return (self.duration(hidden).square().mean() + self.flow.output(hidden).square().mean()
                + self.source_filter(hidden).square().mean() + self.macro_env(hidden).square().mean()
                + self.conv_head(hidden.transpose(1, 2)).square().mean() + self.scalar.square())


class V3OptimizerTests(unittest.TestCase):
    """审计实际 Parameter 身份，不能只比较参数名称数量。"""

    def test_parameter_partition_is_complete_unique_and_role_correct(self):
        model = SmallOptimizerModel()
        optimizer = build_optimizer(model, TrainingConfig())
        report = optimizer_routing_report(model, optimizer)
        muon = set(report['muon']['names'])
        adam = set(report['adamw']['names'])
        self.assertEqual(muon, {'pitch_condition_backbone.weight', 'mel_encoder_backbone.weight', 'flow.decoder.weight'})
        self.assertFalse(muon & adam)
        expected = {name for name, parameter in model.named_parameters() if parameter.requires_grad}
        self.assertEqual(muon | adam, expected)
        for name in ('embedding.weight', 'norm.weight', 'norm.bias', 'conv.weight', 'scalar'):
            self.assertIn(name, adam)
        for prefix in ('duration.', 'flow.output.', 'source_filter.', 'macro_env.', 'conv_head.'):
            self.assertTrue(any(name.startswith(prefix) for name in adam), prefix)
            self.assertFalse(any(name.startswith(prefix) for name in muon), prefix)
        self.assertFalse(any(name.startswith('frozen_teacher.') for name in muon | adam))
        self.assertEqual(report['trainable_parameters'], sum(p.numel() for p in model.parameters() if p.requires_grad))

    def test_shared_embedding_or_output_parameter_has_one_adamw_owner(self):
        model = nn.Module()
        model.backbone = nn.Linear(8, 8, bias=False)
        model.embedding = nn.Embedding(8, 8)
        model.embedding.weight = model.backbone.weight
        model.internal = nn.Linear(8, 8, bias=False)
        model.output = mark_adamw(nn.Linear(8, 8, bias=False))
        model.output.weight = model.internal.weight
        optimizer = build_optimizer(model, TrainingConfig())
        report = optimizer_routing_report(model, optimizer)
        self.assertEqual(report['muon']['tensor_count'], 0)
        self.assertEqual(report['adamw']['tensor_count'], 2)
        self.assertEqual(len(optimizer.optimizers), 1)

    def test_explicit_module_names_are_exact_and_shared_aliases_are_supported(self):
        model = nn.Module()
        model.head = nn.Sequential(nn.Linear(8, 8), nn.Linear(8, 1))
        model.head_backbone = nn.Linear(8, 8)
        model.alias = model.head
        selected = {id(p) for p in get_params_for_muon(model, adamw_module_names=['alias'])}
        self.assertEqual(selected, {id(model.head_backbone.weight)})
        for names in (['missing'], 'head'):
            with self.subTest(names=names), self.assertRaises(ValueError):
                get_params_for_muon(model, adamw_module_names=names)

    def test_invalid_module_marker_does_not_silently_route(self):
        model = nn.Linear(8, 8)
        model.optimizer_type = 'admaw'
        with self.assertRaises(ValueError):
            build_optimizer(model, TrainingConfig())

    def test_empty_branches_and_fully_frozen_model(self):
        only_muon = build_optimizer(nn.Linear(4, 4, bias=False), TrainingConfig())
        self.assertEqual(len(only_muon.optimizers), 1)
        self.assertIsInstance(only_muon.optimizers[0], Muon)
        only_adam = build_optimizer(nn.Embedding(8, 4), TrainingConfig())
        self.assertEqual(len(only_adam.optimizers), 1)
        self.assertIsInstance(only_adam.optimizers[0], torch.optim.AdamW)
        with self.assertRaises(ValueError):
            build_optimizer(nn.Linear(4, 4).requires_grad_(False), TrainingConfig())
        with self.assertRaises(ValueError):
            only_muon.add_param_group({'params': [only_muon.param_groups[0]['params'][0]]})

    def test_explicit_unfreeze_keeps_internal_matrix_in_muon(self):
        # 冻结时不建动量，显式解冻增组后仍使用原模块角色，不能静默掉到 AdamW。
        model = nn.Module()
        model.backbone = nn.Linear(4, 4, bias=False)
        model.later = nn.Linear(4, 4, bias=False).requires_grad_(False)
        optimizer = build_optimizer(model, TrainingConfig())
        model.later.requires_grad_(True)
        optimizer.add_param_group({'params': list(model.later.parameters()), 'param_names': ['later.weight']})
        report = optimizer_routing_report(model, optimizer)
        self.assertEqual(set(report['muon']['names']), {'backbone.weight', 'later.weight'})
        self.assertEqual(report['adamw']['tensor_count'], 0)

    def test_standalone_muon_rejects_nonmatrix_parameters(self):
        with self.assertRaises(ValueError):
            Muon([nn.Parameter(torch.ones(4, 4, 3))])

    def test_routing_audit_detects_a_dropped_or_duplicate_parameter(self):
        model = SmallOptimizerModel()
        optimizer = build_optimizer(model, TrainingConfig())
        child_group = optimizer.optimizers[0].param_groups[0]['params']
        removed = child_group.pop()
        with self.assertRaisesRegex(ValueError, '遗漏'):
            optimizer_routing_report(model, optimizer)
        child_group.append(removed)
        child_group.append(removed)
        with self.assertRaisesRegex(ValueError, '重复'):
            optimizer_routing_report(model, optimizer)

    def test_real_cpu_and_cuda_step_updates_both_branches_and_keeps_frozen_weights(self):
        devices = ['cpu'] + (['cuda'] if torch.cuda.is_available() else [])
        for device in devices:
            with self.subTest(device=device):
                torch.manual_seed(20261208)
                model = SmallOptimizerModel().to(device)
                optimizer = build_optimizer(model, TrainingConfig())
                before = {name: parameter.detach().clone() for name, parameter in model.named_parameters()}
                loss = model(torch.tensor([[1, 2, 3], [4, 5, 6]], device=device))
                self.assertTrue(torch.isfinite(loss))
                loss.backward()
                for name, parameter in model.named_parameters():
                    if parameter.requires_grad:
                        self.assertIsNotNone(parameter.grad, name)
                        self.assertTrue(torch.isfinite(parameter.grad).all(), name)
                optimizer.step()
                self.assertEqual(optimizer.completed_steps, 1)
                for name, parameter in model.named_parameters():
                    self.assertTrue(torch.isfinite(parameter).all(), name)
                    if parameter.requires_grad:
                        self.assertFalse(torch.equal(parameter, before[name]), name)
                    else:
                        torch.testing.assert_close(parameter, before[name], rtol=0., atol=0.)
                report = optimizer_routing_report(model, optimizer)
                self.assertGreater(report['muon']['tensor_count'], 0)
                self.assertGreater(report['adamw']['tensor_count'], 0)
                self.assertTrue(all(len(child.state) > 0 for child in optimizer.optimizers))
                optimizer.zero_grad()
                self.assertTrue(all(p.grad is None for p in model.parameters()))

    def test_real_step_state_resume_repeats_next_update_and_rejects_corruption(self):
        torch.manual_seed(101)
        first = SmallOptimizerModel()
        first_optimizer = build_optimizer(first, TrainingConfig())
        tokens = torch.tensor([[2, 3, 5], [7, 11, 13]])
        first(tokens).backward()
        first_optimizer.step()
        first_optimizer.zero_grad()
        second = deepcopy(first)
        second_optimizer = build_optimizer(second, TrainingConfig())
        saved = deepcopy(first_optimizer.state_dict())
        parameters = [(name, p) for name, p in second.named_parameters() if p.requires_grad]
        validate_optimizer_state(saved, second_optimizer, parameters, step=1)
        for model, optimizer in ((first, first_optimizer), (second, second_optimizer)):
            model(tokens).backward()
            optimizer.step()
        for (name, left), (_, right) in zip(first.named_parameters(), second.named_parameters()):
            torch.testing.assert_close(left, right, rtol=0., atol=0., msg=name)
        damaged = deepcopy(second_optimizer.state_dict())
        damaged['optimizers'][0]['state'].clear()
        with self.assertRaises(CheckpointError):
            validate_optimizer_state(damaged, second_optimizer, parameters, step=2)

    def test_lr_schedule_uses_fixed_clock_and_is_continuous_at_join(self):
        config = load_config()
        training = config.training
        short = replace(training, max_steps=2000)
        long = replace(training, max_steps=500000)
        updates = (1, 3999, 4000, 4001, 19999, 20000, 20001, 25000, 25001, 80000, 500000)
        for update in updates:
            self.assertEqual(learning_rate_for_update(short, update), learning_rate_for_update(long, update))
        self.assertEqual(learning_rate_for_update(config, 1), training.learning_rate / 4000)
        self.assertEqual(learning_rate_for_update(config, 4000), training.learning_rate)
        join = training.learning_rate * .5 * (1. + math.cos(math.pi * 16000 / 96000))
        for update in (20000, 20001, 25000):
            self.assertAlmostEqual(learning_rate_for_update(config, update), join, places=15)
        self.assertAlmostEqual(learning_rate_for_update(config, 25001), join * .8, places=15)
        self.assertLess(learning_rate_for_update(config, 500000), 1.e-12)
        for invalid in (0, -1, True, 1.5):
            with self.assertRaises(ValueError):
                learning_rate_for_update(config, invalid)

    def test_formal_768_models_meta_partition(self):
        # 导入正式模型而非复制测试替身，确保新头/新增内部矩阵不会绕过分流门禁。
        from modules.neural.split import AcousticSinger, VarianceSinger
        for filename, model_type in (('variance', VarianceSinger), ('acoustic', AcousticSinger)):
            with self.subTest(model=filename):
                config = load_config(f'configs/{filename}.yaml')
                with torch.device('meta'):
                    model = model_type(config, vocabulary=500, speakers=20, languages=3)
                optimizer = build_optimizer(model, config)
                report = optimizer_routing_report(model, optimizer)
                self.assertGreater(report['muon']['parameter_count'], 0)
                self.assertGreater(report['adamw']['parameter_count'], 0)
                self.assertEqual(report['trainable_tensors'], report['muon']['tensor_count'] + report['adamw']['tensor_count'])
                self.assertTrue(all(parameter.device.type == 'meta' for parameter in model.parameters()))
                # 唯一全层独立 FFN4 结构的精确基准。
                expected_count = {'variance': 588776525, 'acoustic': 605877784}[filename]
                self.assertEqual(report['trainable_parameters'], expected_count)
                from modules.neural.blocks import SequenceBlock
                blocks = [module for module in model.modules() if isinstance(module, SequenceBlock)]
                self.assertEqual(len(blocks), 32)
                layer_parameter_ids = [id(parameter) for block in blocks for parameter in block.parameters()]
                self.assertEqual(len(layer_parameter_ids), len(set(layer_parameter_ids)), '禁止跨层共享参数')
                for block in blocks:
                    for feedforward in (block.ff1, block.ff2):
                        self.assertEqual(feedforward.expand.in_features, 768)
                        self.assertEqual(feedforward.expand.out_features, 2 * 768 * 4)
                        self.assertEqual(feedforward.project.in_features, 768 * 4)
                        self.assertEqual(feedforward.project.out_features, 768)
                    self.assertIsNot(block.ff1.expand.weight, block.ff2.expand.weight)
                # 显式声明为输出头的完整容器必须 100% 属于 AdamW。
                adam_ids = {id(parameter) for child in optimizer.optimizers if isinstance(child, torch.optim.AdamW)
                            for group in child.param_groups for parameter in group['params']}
                heads = [(name, module) for name, module in model.named_modules()
                         if getattr(module, 'optimizer_type', None) == 'adamw']
                self.assertTrue(heads)
                required_heads = (('duration', 'prior.pitch', 'prior.voicing', 'prior.periodicity',
                                   'prior.onset', 'prior.vibrato', 'prior.phase', 'prior.egg', 'prior.hf',
                                   'prior.dynamics', 'prior.oral_projection', 'prior.oral_polarity')
                                  if filename == 'variance' else ('macro_env', 'mel', 'flow.output', 'source_filter'))
                for name in required_heads:
                    module = model.get_submodule(name)
                    self.assertTrue({id(p) for p in module.parameters() if p.requires_grad} <= adam_ids, name)
                for name, module in heads:
                    self.assertTrue({id(p) for p in module.parameters() if p.requires_grad} <= adam_ids, name)
                print(f'META {filename}: parameters={report["trainable_parameters"]:,}; '
                      f'Muon={report["muon"]["tensor_count"]}; AdamW={report["adamw"]["tensor_count"]}')


if __name__ == '__main__':
    unittest.main(verbosity=2)
