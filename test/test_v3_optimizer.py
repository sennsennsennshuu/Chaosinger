"""v3 优化器专项门禁：真实参数分流、正式 meta 模型与本机小步更新。

小步更新只使用随机初始化的测试网络，绝不加载/修改既有权重或启动正式训练。
唯一正式 384d 模型只在 meta 设备实例化；参数分组使用与训练相同的构建器。
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
import json
import math
from pathlib import Path
from types import SimpleNamespace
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

    def test_missing_learning_fields_use_flash_defaults(self):
        # 空映射与属性对象绕过 dataclass 默认值；两种公开输入都不能落回旧学习率。
        configurations = ({}, {'training': {}}, SimpleNamespace(),
                          SimpleNamespace(training=SimpleNamespace()))
        for config in configurations:
            with self.subTest(config=config):
                model = nn.Linear(4, 4)
                optimizer = build_optimizer(model, config)
                self.assertTrue(all(group['lr'] == 1.5e-4 for group in optimizer.param_groups))
                self.assertEqual(learning_rate_for_update(config, 1), 1.5e-4 / 2500)
                self.assertEqual(learning_rate_for_update(config, 2500), 1.5e-4)
                # 预热结束后的第 1 步进入缓降，显式字段与省略字段仍须使用相同时钟。
                explicit = {'learning_rate': 1.5e-4, 'warmup_steps': 2500}
                for update in (2499, 2501, 20000, 25001):
                    self.assertEqual(learning_rate_for_update(config, update),
                                     learning_rate_for_update(explicit, update))

    def test_lr_schedule_uses_fixed_clock_and_is_continuous_at_join(self):
        config = load_config()
        training = config.training
        short = replace(training, max_steps=2000)
        long = replace(training, max_steps=500000)
        updates = (1, 2499, 2500, 2501, 19999, 20000, 20001, 25000, 25001, 80000, 500000)
        for update in updates:
            self.assertEqual(learning_rate_for_update(short, update), learning_rate_for_update(long, update))
        self.assertEqual(learning_rate_for_update(config, 1), training.learning_rate / 2500)
        self.assertEqual(learning_rate_for_update(config, 2500), training.learning_rate)
        join = training.learning_rate * .5 * (1. + math.cos(math.pi * 17500 / 97500))
        for update in (20000, 20001, 25000):
            self.assertAlmostEqual(learning_rate_for_update(config, update), join, places=15)
        self.assertAlmostEqual(learning_rate_for_update(config, 25001), join * .8, places=15)
        self.assertLess(learning_rate_for_update(config, 500000), 1.e-12)
        for invalid in (0, -1, True, 1.5):
            with self.assertRaises(ValueError):
                learning_rate_for_update(config, invalid)

    def test_finetune_schedule_uses_independent_400_step_warmup(self):
        # 精调从新的 LR 时钟起步，不能继续使用预训练 2500 步预热或沿用旧 500 步。
        training = replace(load_config().training, learning_rate=5.e-5, warmup_steps=400)
        self.assertEqual(learning_rate_for_update(training, 1), 5.e-5 / 400)
        self.assertAlmostEqual(learning_rate_for_update(training, 399), 5.e-5 * 399 / 400, places=15)
        self.assertEqual(learning_rate_for_update(training, 400), 5.e-5)
        self.assertLess(learning_rate_for_update(training, 401), 5.e-5)
        join = 5.e-5 * .5 * (1. + math.cos(math.pi * 19600 / 99600))
        for update in (20000, 20001, 25000):
            self.assertAlmostEqual(learning_rate_for_update(training, update), join, places=15)
        self.assertAlmostEqual(learning_rate_for_update(training, 25001), join * .8, places=15)

    def test_formal_384_models_meta_partition(self):
        # 导入正式模型而非测试替身；实际 Parameter 身份决定分流，不能伪造计数。
        from modules.neural.blocks import SequenceBlock
        from modules.neural.split import AcousticSinger, VarianceSinger
        scenarios = (
            ('reference', (500, 20, 3), {
                'variance': (124830029, (237, 124013952), (401, 816077)),
                'acoustic': (129226648, (260, 128462976), (392, 763672)),
            }),
            ('production', (169, 24, 4), {
                'variance': (124704845, (237, 124013952), (401, 690893)),
                'acoustic': (129101464, (260, 128462976), (392, 638488)),
            }),
        )
        results = {}
        for scenario, sizes, expectations in scenarios:
            results[scenario] = {'vocabulary': sizes[0], 'speakers': sizes[1], 'languages': sizes[2], 'models': {}}
            for filename, model_type in (('variance', VarianceSinger), ('acoustic', AcousticSinger)):
                with self.subTest(tables=scenario, model=filename):
                    config = load_config(f'configs/{filename}.yaml')
                    with torch.device('meta'):
                        model = model_type(config, *sizes)
                    optimizer = build_optimizer(model, config)
                    report = optimizer_routing_report(model, optimizer)
                    expected_count, expected_muon, expected_adam = expectations[filename]
                    self.assertEqual(report['trainable_parameters'], expected_count)
                    for branch, expected in (('muon', expected_muon), ('adamw', expected_adam)):
                        self.assertEqual((report[branch]['tensor_count'], report[branch]['parameter_count']), expected)
                    self.assertEqual(report['trainable_tensors'], expected_muon[0] + expected_adam[0])
                    self.assertEqual(report['frozen_tensors'], 0)
                    self.assertTrue(all(parameter.device.type == 'meta' for parameter in model.parameters()))
                    self.assertTrue(all(not child.state for child in optimizer.optimizers))
                    blocks = [module for module in model.modules() if isinstance(module, SequenceBlock)]
                    self.assertEqual(len(blocks), 27)
                    layer_parameter_ids = [id(parameter) for block in blocks for parameter in block.parameters()]
                    self.assertEqual(len(layer_parameter_ids), len(set(layer_parameter_ids)), '禁止跨层共享参数')
                    for block in blocks:
                        for feedforward in (block.ff1, block.ff2):
                            self.assertEqual(feedforward.expand.in_features, 384)
                            self.assertEqual(feedforward.expand.out_features, 2 * 384 * 4)
                            self.assertEqual(feedforward.project.in_features, 384 * 4)
                            self.assertEqual(feedforward.project.out_features, 384)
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
                    for head_name in required_heads:
                        module = model.get_submodule(head_name)
                        self.assertTrue({id(p) for p in module.parameters() if p.requires_grad} <= adam_ids, head_name)
                    for head_name, module in heads:
                        self.assertTrue({id(p) for p in module.parameters() if p.requires_grad} <= adam_ids, head_name)
                    results[scenario]['models'][filename] = {
                        'parameters': report['trainable_parameters'], 'tensors': report['trainable_tensors'],
                        'muon': {key: report['muon'][key] for key in ('tensor_count', 'parameter_count')},
                        'adamw': {key: report['adamw'][key] for key in ('tensor_count', 'parameter_count')},
                        'independent_layers': len(blocks), 'complete_unique_partition': True,
                    }
                    print(f'META {scenario}/{filename}: parameters={report["trainable_parameters"]:,}; '
                          f'Muon={expected_muon}; AdamW={expected_adam}')
        directory = Path('artifacts/v3_gates')
        directory.mkdir(parents=True, exist_ok=True)
        (directory / 'optimizer_384_meta_partition.json').write_text(json.dumps({
            'schema_version': 3, 'width': 384, 'ffn_multiplier': 4, 'table_scenarios': results,
        }, ensure_ascii=False, indent=2), encoding='utf-8')


if __name__ == '__main__':
    unittest.main(verbosity=2)
