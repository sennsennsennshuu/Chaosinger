"""v3模型专项门禁；小fixture仅验证边界，正式GPU门禁显式使用完整384d。

运行：env/Scripts/python.exe -B -m unittest test.test_v3_model -v
正式GPU：env/Scripts/python.exe -B test/test_v3_model.py --formal-cuda
全部报告仅写入artifacts/v3_gates，不创建或修改v2文件与模型权重。
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import gc
import hashlib
import json
import math
from pathlib import Path
import sys
import time
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

# 直接运行测试时仅加入当前项目根；路径始终从相对的test目录解析。
sys.path.insert(0, str(Path('.').resolve()))
import numpy as np
import torch
from torch import nn

from basics.config import load_config
from basics.contract import (CONTRACT_BUFFER, STATE_DIM, STATE_FIELDS, STATE_INDEX,
    STATE_NAMES, attach_contract, contract, decode_state, encode_state, neutral_state_values,
    require_contract, validate_state)
from basics.controls import CATEGORIES, encode_overrides
from basics.vocal_outputs import decode_named_vocal_state
from modules.neural.blocks import DropPath, RotaryAttention, SequenceBlock
from modules.neural.identity_film import create_identity_modulations
from modules.neural.model import note_phase_clock
from modules.neural.split import AcousticSinger, VarianceSinger
from modules.optimizer import AdamWLinear

FORMAL_CUDA = False


def fixture_config(formal=False):
    """正式结构直接读取真实 YAML；小规格仅用于内部边界测试，不设配置降档。"""
    if formal:
        return load_config()
    m = NS(hidden_size=32, num_heads=4,
        encoder_layers=1, state_layers=1, phonator_layers=2, flow_layers=1,
        ffn_multiplier=4, kernel_size=3, dropout=0., drop_path_rate=0.,
        state_stride=2, gradient_checkpointing=True,
        pitch_limit_cents=1200., mel_mean=-5., mel_std=3., flow_steps=8,
        reflow_t0=.4, voicing_threshold=.5,
        source_filter_revision=3, source_filter_residual_limit=.25)
    return NS(schema_version=3, model=m,
              audio={'sample_rate':44100, 'hop_size':512, 'num_mels':16})


def fixture_batch(device='cpu', frames=32, batch_size=2):
    """完整合法谱面，含重复同音符及1基音素映射；不是实录标注替身。"""
    phase = torch.arange(frames, device=device).float() / frames
    mask = torch.ones((batch_size, frames), device=device, dtype=torch.bool)
    index = torch.arange(frames, device=device).long() * 3 // frames + 1
    return {'tokens':torch.tensor([[1,2,3]] * batch_size, device=device),
        'speaker_id':torch.arange(batch_size, device=device).long(),
        'language_id':torch.zeros(batch_size, device=device, dtype=torch.long),
        'mel2ph':index[None].expand(batch_size,-1), 'frame_mask':mask,
        'note_midi':torch.full_like(mask,69,dtype=torch.float32),
        'note_rest':torch.zeros_like(mask), 'note_phase':phase[None].expand(batch_size,-1),
        'phone_phase':(phase * 3. % 1.)[None].expand(batch_size,-1),
        'note_duration':torch.full_like(mask,frames*512/44100,dtype=torch.float32)}


def fixture_state(batch):
    values = {field.name: torch.full_like(batch['note_midi'], field.neutral) for field in STATE_FIELDS}
    values.update(f0=torch.full_like(batch['note_midi'],440.),
                  voiced=batch['frame_mask'].float())
    return encode_state(values, batch['frame_mask'])


def record(name, data):
    directory = Path('artifacts/v3_gates')
    directory.mkdir(parents=True, exist_ok=True)
    (directory / name).write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')


def formal_model_source_files():
    """绑定正式模型的真实数学源码、三份配置和门禁自身，键始终为项目相对路径。

    门禁前后分别取完整快照；执行期间若修改、新增或移除受控源码，禁止签发
    passed 回执。只绑定本次模型证据所依赖的文件，不受其它 worker 无关文档影响。
    """
    names = sorted({path.as_posix() for folder in ('basics', 'modules')
                    for path in Path(folder).rglob('*.py')} | {
        'configs/base.yaml', 'configs/variance.yaml', 'configs/acoustic.yaml', 'test/test_v3_model.py'})
    return {name: hashlib.sha256(Path(name).read_bytes()).hexdigest() for name in names}


class ModelContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def setUp(self):
        torch.manual_seed(711)
        self.config = fixture_config()
        self.batch = fixture_batch()

    def test_physical_registry_roundtrip_and_padding(self):
        self.assertEqual(STATE_DIM,32)
        self.assertEqual(set(CATEGORIES),{'onset'})
        self.assertEqual(len(set(STATE_NAMES)),STATE_DIM)
        require_contract(contract())
        with self.assertRaises(ValueError):
            require_contract({'revision':3,'state_dim':32})
        state = fixture_state(self.batch)
        physical = decode_state(state,self.batch['frame_mask'])
        torch.testing.assert_close(encode_state(physical,self.batch['frame_mask']),state)
        expected = decode_named_vocal_state(state.numpy(),self.batch['frame_mask'].numpy())
        for name in STATE_NAMES:
            np.testing.assert_allclose(expected[name],physical[name].numpy(),atol=1e-5)
        with self.assertRaises(ValueError):
            validate_state(state[...,:19],self.batch['frame_mask'])
        with self.assertRaises(ValueError):
            encode_state({'f0':physical['f0']})

    def test_state_helpers_reject_broadcast_and_unknown_axes(self):
        physical = {field.name:torch.full((1,1),field.neutral) for field in STATE_FIELDS}
        with self.assertRaisesRegex(ValueError,'广播'):
            encode_state(physical,torch.ones((2,3),dtype=torch.bool))
        state = encode_state(physical)
        with self.assertRaisesRegex(ValueError,'广播'):
            decode_state(state.expand(2,3,-1),torch.ones((1,3),dtype=torch.bool))
        with self.assertRaises(ValueError):
            encode_state({**physical,'unknown_axis':torch.ones((1,1))})
        with self.assertRaises(ValueError):
            encode_state({**physical,'dyn_log_rms':torch.ones((1,2))})

    def test_state_decode_rejects_integer_storage_and_metadata_float_revision(self):
        with self.assertRaises(ValueError):
            decode_state(torch.zeros((1,1,32),dtype=torch.int64))
        with self.assertRaises(ValueError):
            decode_named_vocal_state(np.zeros((1,1,32),np.int64),np.ones((1,1),bool))
        bad = deepcopy(contract())
        bad['revision'] = 3.0
        with self.assertRaises(ValueError):
            require_contract(bad)
        bad = deepcopy(contract())
        bad['fields'][0]['lower'] = False
        with self.assertRaises(ValueError):
            require_contract(bad)
        require_contract(contract())

    def test_padding_nan_is_excluded_without_broadcast_or_valid_fill(self):
        physical = {field.name:torch.full((1,2),field.neutral) for field in STATE_FIELDS}
        physical['egg_contact_quotient'][0,1] = float('nan')
        mask = torch.tensor([[True,False]])
        state = encode_state(physical,mask)
        torch.testing.assert_close(state[:,1],torch.zeros((1,32)))
        state[:,1] = float('nan')
        decoded = decode_state(state,mask)
        self.assertTrue(all(value[0,1].item()==0. for value in decoded.values()))
        # 有效区无标签仍保留NaN，由独立weight退出监督，不能改成中性标签。
        state[0,0,STATE_INDEX['egg_contact_quotient']] = float('nan')
        self.assertTrue(torch.isnan(decode_state(state,mask)['egg_contact_quotient'][0,0]))

    def test_strict_checkpoint_rejects_v2_even_nonstrict_before_mutation(self):
        model = VarianceSinger(self.config,32,4,2)
        original = model.phone.weight.detach().clone()
        correct = model.state_dict()
        self.assertEqual(correct[CONTRACT_BUFFER].dtype,torch.int64)
        self.assertEqual(correct[CONTRACT_BUFFER].item(),3)
        for marker in (None,torch.tensor(2),torch.tensor(3.),torch.tensor([3])):
            weights = dict(correct)
            weights['phone.weight'] = torch.zeros_like(original)
            if marker is None:
                weights.pop(CONTRACT_BUFFER)
            else:
                weights[CONTRACT_BUFFER] = marker
            with self.assertRaisesRegex(RuntimeError,'v3'):
                model.load_state_dict(weights,strict=False)
            torch.testing.assert_close(model.phone.weight,original)
        model.load_state_dict(correct,strict=True)
        weights = dict(correct)
        weights['legacy_prior.mean.weight'] = torch.zeros((12,32))
        with self.assertRaises(RuntimeError):
            model.load_state_dict(weights,strict=False)

    def test_variance_api_and_state_match_actual_f0_decomposition(self):
        model = VarianceSinger(self.config,32,4,2).eval()
        output = model(self.batch)
        for name in (*STATE_NAMES,'state','condition_state','log_duration',
                     'voiced_logits','voicing_logit','oral_polarity_logits'):
            self.assertIn(name,output)
        validate_state(output['state'],self.batch['frame_mask'])
        physical = decode_state(output['state'],self.batch['frame_mask'])
        for name in STATE_NAMES:
            torch.testing.assert_close(physical[name],output[name].float(),atol=4e-4,rtol=2e-5)
        expected = 440. * torch.exp2(output['pitch_cents']/1200.)
        torch.testing.assert_close(output['f0_continuous'],expected)
        torch.testing.assert_close(output['pitch_cents'],
            output['base_cents']+output['transition_cents']+output['vibrato_cents'])
        self.assertEqual(output['oral_polarity_logits'].shape,(2,32,4,3))
        self.assertFalse(any('registration' in key or 'legacy' in key for key in model.state_dict()))
        self.assertNotIn('flow_loss',output)

    def test_user_vibrato_edit_couples_pitch_and_dynamics(self):
        model = VarianceSinger(self.config,32,4,2).eval()
        encoded = encode_overrides({'vibrato_rate_hz':7.,'vibrato_extent_cents':80.},32,512/44100)
        overrides = {name:torch.from_numpy(value)[None].expand(2,-1,-1) for name,value in encoded.items()}
        base = model(self.batch)
        edited = model(self.batch,overrides)
        torch.testing.assert_close(edited['vibrato_rate_hz'],torch.full((2,32),7.))
        torch.testing.assert_close(edited['vibrato_extent_cents'],torch.full((2,32),80.))
        self.assertGreater((base['vibrato_cents']-edited['vibrato_cents']).abs().max().item(),1.)
        self.assertGreater((base['dyn_log_rms']-edited['dyn_log_rms']).abs().max().item(),1e-6)
        with self.assertRaises(ValueError):
            encode_overrides({'breath_support':.5},32,512/44100)
        # 颤音音分是受监督的派生量，编辑时必须改速率/幅度，不能静默覆盖失败。
        with self.assertRaises(ValueError):
            encode_overrides({'vibrato_cents':20.},32,512/44100)

    def test_f0_joint_boundary_preserves_decomposition_and_state_domain(self):
        model = VarianceSinger(self.config,32,4,2).eval()
        with torch.no_grad():
            model.prior.pitch.weight.zero_()
            model.prior.pitch.bias.fill_(8.)
            model.prior.voicing.weight.zero_()
            model.prior.voicing.bias.fill_(8.)
            for midi in (76.,105.,127.):
                batch = fixture_batch(frames=32,batch_size=1)
                batch['note_midi'].fill_(midi)
                output = model(batch)
                validate_state(output['state'],batch['frame_mask'])
                self.assertLessEqual(output['f0'].max().item(),4000.)
                total = output['base_cents']+output['transition_cents']+output['vibrato_cents']
                frequency = (440.*torch.exp2((batch['note_midi'].double()-69.)/12.+total.double()/1200.)).float()
                torch.testing.assert_close(output['f0'],frequency)
                torch.testing.assert_close(output['pitch_cents'],total)
                self.assertTrue((output['base_cents'].abs()<=1200.).all())
                self.assertTrue((output['transition_cents'].abs()<=2400.).all())
        bad = fixture_config()
        bad.model.pitch_limit_cents = 2400.
        with self.assertRaises(ValueError):
            VarianceSinger(bad,32,4,2)

    def test_acoustic_api_interleaved_macro_and_no_implicit_state(self):
        model = AcousticSinger(self.config,32,4,2).eval()
        with self.assertRaisesRegex(ValueError,'物理条件'):
            model(self.batch)
        batch = {**self.batch,'f0':torch.full((2,32),440.),
                 'voiced':self.batch['frame_mask'],'state':fixture_state(self.batch)}
        output = model(batch)
        for name in ('mel','normalized_mel','hidden','code','source_filter','macro_env'):
            self.assertIn(name,output)
        self.assertEqual(output['source_filter'].shape,(2,32,12))
        self.assertEqual(output['macro_env'].shape,(2,32,12))
        self.assertTrue((output['macro_env']>=0.).all())
        for index,name in enumerate(('macro_pos_env','macro_neg_env','macro_rms_env')):
            torch.testing.assert_close(output[name],output['macro_env'][...,index::3])
        self.assertNotIn('flow_loss',output)
        with self.assertRaises(ValueError):
            model(batch,state=batch['state'][...,:19],f0=batch['f0'],voiced=batch['voiced'])

    def test_full_sdpa_reads_future_and_masks_padding(self):
        attention = RotaryAttention(16,2,0.).eval()
        x = torch.randn((1,8,16),requires_grad=True)
        mask = torch.ones((1,8),dtype=torch.bool)
        output = attention(x,mask)
        output[:,0].square().sum().backward()
        self.assertGreater(x.grad[:,-1].abs().sum().item(),0.)
        mask[:,-1] = False
        y = x.detach().clone().requires_grad_()
        attention(y,mask)[:,0].square().sum().backward()
        self.assertEqual(y.grad[:,-1].abs().sum().item(),0.)

    def test_residual_scaling_and_all_film_zero(self):
        torch.manual_seed(19)
        shallow = SequenceBlock(32,4,4,3,0.,32,total_layers=1)
        torch.manual_seed(19)
        deep = SequenceBlock(32,4,4,3,0.,32,total_layers=16)
        for name in ('ff1.project','attention.output','conv_out','ff2.project'):
            torch.testing.assert_close(deep.get_submodule(name).weight,shallow.get_submodule(name).weight/4.)
        self.assertEqual(deep.modulation.weight.count_nonzero().item(),0)
        self.assertEqual(deep.modulation.bias.count_nonzero().item(),0)
        for layer in create_identity_modulations(32,3):
            self.assertEqual(layer.weight.count_nonzero().item(),0)

    def test_drop_path_linear_schedule_and_eval_identity(self):
        config = fixture_config()
        config.model.drop_path_rate = .1
        for cls in (VarianceSinger,AcousticSinger):
            model = cls(config,32,4,2)
            rates = [module.drop_path.probability for module in model.modules() if isinstance(module,SequenceBlock)]
            np.testing.assert_allclose(rates,np.linspace(0.,.1,5))
        path = DropPath(.5)
        x = torch.ones((128,3,4))
        self.assertEqual(set(path(x).unique().tolist()),{0.,2.})
        path.eval()
        torch.testing.assert_close(path(x),x)

    def test_zero_percent_speaker_uses_all_rows_and_layer_identity(self):
        model = AcousticSinger(self.config,32,4,2)
        condition = model._speaker_condition(torch.tensor([0,2]),torch.zeros(2))
        expected = model.speaker.weight.mean(0,dtype=torch.float64).float()
        torch.testing.assert_close(condition,expected[None].expand(2,-1))
        condition.sum().backward()
        torch.testing.assert_close(model.speaker.weight.grad,torch.full_like(model.speaker.weight,.5))
        self.assertEqual(len(model.identity_phonator),self.config.model.phonator_layers)
        torch.testing.assert_close(model._speaker_condition(torch.tensor([0,2]),torch.ones(2)),
                                   model.speaker(torch.tensor([0,2])))

    def test_note_clock_repeated_note_reset_and_cropped_offset(self):
        batch = fixture_batch(frames=16,batch_size=1)
        dt = 512/44100
        batch['note_duration'][:] = 8*dt
        batch['note_phase'] = (torch.arange(16).float()%8/8.)[None]
        phase = note_phase_clock(torch.full((1,16),5.),torch.zeros((1,16)),batch,seconds_per_frame=dt)
        torch.testing.assert_close(phase[:,:8],phase[:,8:])
        cropped = {name:(value[:,3:] if value.ndim==2 and value.shape[1]==16 else value)
                   for name,value in batch.items()}
        result = note_phase_clock(torch.full((1,13),5.),torch.zeros((1,13)),cropped,seconds_per_frame=dt)
        torch.testing.assert_close(result,phase[:,3:],atol=1e-6,rtol=1e-6)

    def test_checkpoint_forward_backward_matches_uncheckpointed(self):
        config = fixture_config()
        first = AcousticSinger(config,32,4,2).train()
        other = deepcopy(first)
        for module in other.modules():
            if hasattr(module,'use_checkpoint'):
                module.use_checkpoint = False
        f0 = torch.full((2,32),440.)
        state = fixture_state(self.batch)
        outputs=[]
        for model in (first,other):
            output = model(self.batch,f0,self.batch['frame_mask'],state)
            loss=output['mel'].square().mean()+output['macro_env'].mean()+output['source_filter'].sum()
            loss.backward()
            outputs.append(output['mel'])
        torch.testing.assert_close(*outputs)
        for (name,a),(other_name,b) in zip(first.named_parameters(),other.named_parameters(),strict=True):
            self.assertEqual(name,other_name)
            if a.grad is not None:
                torch.testing.assert_close(a.grad,b.grad)

    def test_real_eight_step_endpoint_is_differentiable_to_coarse_hidden_and_flow(self):
        model = AcousticSinger(self.config,32,4,2).train()
        output = model(self.batch,torch.full((2,32),440.),self.batch['frame_mask'],fixture_state(self.batch))
        output['normalized_mel'].retain_grad()
        output['flow_hidden'].retain_grad()
        noise = torch.randn_like(output['normalized_mel'])
        endpoint = model.flow.endpoint(output['normalized_mel'],output['flow_hidden'],output['code'],
                                       self.batch['frame_mask'],noise,steps=8)
        endpoint.square().mean().backward()
        for value in (output['normalized_mel'].grad,output['flow_hidden'].grad,
                      model.mel.weight.grad,model.flow.output.weight.grad):
            self.assertIsNotNone(value)
            self.assertTrue(torch.isfinite(value).all())
            self.assertGreater(value.abs().sum().item(),0.)
        sampled = model.flow.sample(output['normalized_mel'].detach(),output['flow_hidden'].detach(),
            output['code'],self.batch['frame_mask'],noise=noise,steps=8)
        torch.testing.assert_close(sampled,endpoint.detach())

    def test_all_output_head_linears_marked_adamw(self):
        variance = VarianceSinger(self.config,32,4,2)
        acoustic = AcousticSinger(self.config,32,4,2)
        for root in (variance.duration,acoustic.mel,acoustic.macro_env,acoustic.source_filter,acoustic.flow.output):
            for module in root.modules():
                if isinstance(module,nn.Linear):
                    self.assertIsInstance(module,AdamWLinear)
        for name,root in variance.prior.named_children():
            if name=='sequence':
                continue
            for module in root.modules():
                if isinstance(module,nn.Linear):
                    self.assertIsInstance(module,AdamWLinear)

    def test_official_384_meta_count_independent_ffn4(self):
        # 两套表都实例化同一份正式数学源码；meta 只省去存储，不替换层或调整计数。
        scenarios = (
            ('reference', (500, 20, 3), (124830029, 129226648)),
            ('production', (169, 24, 4), (124704845, 129101464)),
        )
        results = {}
        for scenario, sizes, expected_counts in scenarios:
            counts = {}
            for (task, cls), expected in zip(
                    (('variance', VarianceSinger), ('acoustic', AcousticSinger)), expected_counts, strict=True):
                with self.subTest(tables=scenario, task=task):
                    config = load_config(f'configs/{task}.yaml')
                    with torch.device('meta'):
                        model = cls(config, *sizes)
                    count = sum(parameter.numel() for parameter in model.parameters())
                    self.assertEqual(count, expected)
                    self.assertEqual(sum(p.numel() * p.element_size() for p in model.parameters()), 4 * expected)
                    self.assertTrue(all(parameter.device.type == 'meta' for parameter in model.parameters()))
                    blocks = [module for module in model.modules() if isinstance(module, SequenceBlock)]
                    self.assertEqual(len(blocks), 27)
                    # 逐层 Parameter 身份必须互异，不能以权重别名隐藏共享或暗减 FFN。
                    parameter_ids = [id(parameter) for block in blocks for parameter in block.parameters()]
                    self.assertEqual(len(parameter_ids), len(set(parameter_ids)), '禁止跨层共享参数')
                    ffn_parameter_ids = [id(parameter) for block in blocks
                                         for feedforward in (block.ff1, block.ff2)
                                         for parameter in feedforward.parameters()]
                    self.assertEqual(len(ffn_parameter_ids), len(set(ffn_parameter_ids)), '两个 FFN 也必须独立')
                    for block in blocks:
                        for feedforward in (block.ff1, block.ff2):
                            self.assertEqual((feedforward.expand.in_features, feedforward.expand.out_features,
                                              feedforward.project.in_features, feedforward.project.out_features),
                                             (384, 3072, 1536, 384))
                        self.assertAlmostEqual(block.residual_init_scale, 1. / math.sqrt(2. * 27))
                    np.testing.assert_allclose([block.drop_path.probability for block in blocks],
                                               np.linspace(0., .1, 27))
                    counts[cls.__name__] = count
            results[scenario] = {'vocabulary': sizes[0], 'speakers': sizes[1], 'languages': sizes[2],
                                 'parameters': counts, 'total': sum(counts.values())}
        reference = results['reference']
        record('model_parameter_counts.json', {'schema_version': 3, 'width': 384,
            'num_heads': 6, 'encoder_layers': 6, 'state_layers': 3, 'phonator_layers': 12, 'flow_layers': 6,
            'vocabulary': 500, 'speakers': 20, 'languages': 3, 'ffn_multiplier': 4,
            'independent_layers': True, 'layer_count': 27, 'parameters': reference['parameters'],
            'total': reference['total'], 'table_scenarios': results,
            'target_policy': '按真实独立层与身份表精确计数，不增删参数凑数',
            'analyzer_metadata_dimensions': 119, 'supervised_dimensions': 117})

    def test_formal_source_snapshot_detects_bound_source_changes(self):
        # 仅验证验签格式及源码漂移检测；不写正式 CUDA 回执，也不执行 GPU 运算。
        snapshot = formal_model_source_files()
        required = {'basics/config.py', 'modules/neural/split.py', 'modules/neural/blocks.py',
                    'configs/base.yaml', 'configs/variance.yaml', 'configs/acoustic.yaml',
                    'test/test_v3_model.py'}
        self.assertTrue(required <= snapshot.keys())
        self.assertTrue(all(not Path(name).is_absolute() and len(digest) == 64
                            for name, digest in snapshot.items()))
        # 模拟门禁期间配置被改动，只替换读取结果，绝不修改共享工作区的真实文件。
        original_read = Path.read_bytes
        def changed_read(path):
            data = original_read(path)
            return data + b'\n# changed during gate\n' if path.as_posix() == 'configs/base.yaml' else data
        with patch.object(Path, 'read_bytes', changed_read):
            modified = formal_model_source_files()
        self.assertNotEqual(snapshot['configs/base.yaml'], modified['configs/base.yaml'])
        self.assertEqual({name for name in snapshot if snapshot[name] != modified[name]}, {'configs/base.yaml'})

    def test_official_384_cuda_bf16_forward_backward(self):
        if not FORMAL_CUDA:
            self.skipTest('需要--formal-cuda显式运行完整384d GPU门禁')
        self.assertTrue(torch.cuda.is_available())
        source_files=formal_model_source_files()
        model_config=load_config().to_dict()['model']
        batch=fixture_batch(device='cuda',frames=16,batch_size=1)
        results={}
        for task, cls, expected in (('variance', VarianceSinger, 124830029),
                                    ('acoustic', AcousticSinger, 129226648)):
            config=load_config(f'configs/{task}.yaml')
            self.assertEqual(config.to_dict()['model'],model_config)
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            started=time.perf_counter()
            model=cls(config,500,20,3).to('cuda').train()
            self.assertEqual(model.config.model.hidden_size,384)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                if cls is VarianceSinger:
                    output=model(batch)
                    loss=output['state'].square().mean()+output['log_duration'].square().mean()
                    loss=loss+output['oral_polarity_logits'].square().mean()+output['voiced_logits'].square().mean()
                else:
                    output=model(batch,torch.full((1,16),440.,device='cuda'),batch['frame_mask'],fixture_state(batch))
                    # 真实8步端点使全部27层均参与前后向；不以coarse-only代替Flow验收。
                    endpoint=model.flow.endpoint(output['normalized_mel'],output['flow_hidden'],output['code'],
                        batch['frame_mask'],torch.randn_like(output['normalized_mel']),steps=8)
                    loss=endpoint.square().mean()+output['macro_env'].square().mean()+output['source_filter'].sum()
            self.assertTrue(torch.isfinite(loss).item())
            loss.backward()
            torch.cuda.synchronize()
            missing=[name for name,value in model.named_parameters() if value.requires_grad and value.grad is None]
            self.assertEqual(missing,[])
            self.assertTrue(all(torch.isfinite(value.grad).all() for value in model.parameters()))
            count=sum(value.numel() for value in model.parameters())
            self.assertEqual(count,expected)
            results[cls.__name__]={'parameters':count,'width':384,'num_heads':6,'layers':27,'batch_size':1,'frames':16,
                'autocast':'bfloat16','gradient_checkpointing':True,'all_parameters_have_finite_gradients':True,
                'peak_allocated_bytes':torch.cuda.max_memory_allocated(),
                'peak_reserved_bytes':torch.cuda.max_memory_reserved(),'seconds':time.perf_counter()-started}
            del model,output,loss
            if cls is AcousticSinger:
                del endpoint
            gc.collect()
            torch.cuda.empty_cache()
        self.assertEqual(set(results),{'VarianceSinger','AcousticSinger'})
        self.assertEqual(formal_model_source_files(),source_files,'正式门禁期间受控源码发生变化，拒绝签收')
        # 只有真实 CUDA 两模型前后向全部通过且源码快照不变，才签发 passed=true。
        record('model_384_cuda_gate.json',{'schema_version':3,'passed':True,
            'source_files':source_files,'model_config':model_config,'device':torch.cuda.get_device_name(0),
            'torch':torch.__version__,'results':results,'training_steps':0,
            'scope':'完整384d工程前后向，不替代正式长训或听感验收'})


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--formal-cuda',action='store_true',help='显式运行完整384d BF16 CUDA前后向门禁，由主代理协调执行')
    args,remaining=parser.parse_known_args()
    # 运行时设置全局开关，方法内部检查；禁止用装饰器提前捕获False。
    FORMAL_CUDA=args.formal_cuda
    unittest.main(argv=[sys.argv[0],*remaining],verbosity=2)
