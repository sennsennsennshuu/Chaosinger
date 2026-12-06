"""把两个独立 checkpoint 导成声学图或表现图；全部公开名称仍由主发布器净化。"""
from __future__ import annotations

import torch
from torch import nn

from basics.controls import CATEGORIES, CONTINUOUS, CONTROL_DIM, REGISTRATION_STRENGTHS
from basics.vocal_outputs import VARIANCE_OUTPUT_NAMES
from deployment.onnx import _BATCH_FIELDS, _OVERRIDE_FIELDS
from modules.neural.acoustic_waveform import render_acoustic_waveform


_VARIANCE_OVERRIDES = _OVERRIDE_FIELDS


class VarianceGraph(nn.Module):
    output_names = VARIANCE_OUTPUT_NAMES

    def __init__(self, model, frozen_speaker=None):
        super().__init__()
        self.model = model
        self.frozen_speaker = frozen_speaker
        self.registration_control_revision = model.config.model.registration_control_revision
        self.override_names = _OVERRIDE_FIELDS
        self.input_names = tuple(name for name in _BATCH_FIELDS
                                 if name != 'speaker_id' or frozen_speaker is None) + self.override_names

    def forward(self, *arguments):
        inputs = dict(zip(self.input_names, arguments, strict=True))
        batch = {name: inputs[name] for name in _BATCH_FIELDS if name in inputs}
        if self.frozen_speaker is not None:
            batch['speaker_id'] = torch.full_like(batch['language_id'], self.frozen_speaker)
        values = self.model.predict(batch, {name: inputs[name] for name in self.override_names})
        # 已编辑的 mel2ph 原样进入表现模型。时长头输出供下一次布局选择，
        # 不在图内重算编辑器提供的音素边界。
        duration = torch.expm1(values['duration_logits'].float().clamp(0., 10.)).clamp_min(1e-4)
        duration = duration * (batch['tokens'] != 0)
        core = (duration, values['f0'], values['voiced'], values['state'], values['base_cents'],
                values['transition_cents'], values['vibrato_cents'],
                values['periodicity_logits'].sigmoid() * batch['frame_mask'])
        state, mask = values['state'], batch['frame_mask']
        # 直接读取真正送往 ACO 的同一状态；不增加随机头，也不重新推断声乐参数。
        # 连续轴从 [-1,1] 转到公开单位；padding 必须再次遮蔽，不能变成中性值。
        continuous = tuple(((state[..., i] + 1.) * (.5 * (spec.upper - spec.lower))
                            + spec.lower) * mask for i, spec in enumerate(CONTINUOUS))
        # 声区和起音已按模型契约编码为连续权重，保留原值及原分组顺序。
        categories = tuple(state[..., CONTROL_DIM + i]
            for i in range(sum(len(choices) for choices in CATEGORIES.values())))
        return core + continuous + categories


class AcousticGraph(nn.Module):
    def __init__(self, model, steps, use_flow, frozen_speaker=None, vocoder=None,
                 expose_source_filter=False):
        super().__init__()
        self.model, self.steps, self.use_flow = model, steps, use_flow
        self.registration_control_revision = model.config.model.registration_control_revision
        self.acoustic_identity_revision = getattr(model.config.model, 'acoustic_identity_revision', 0)
        if self.acoustic_identity_revision in (1, 2):
            # 导出不另建歌手表或二次叠加；严格复用核心render_external中的
            # 两个无bias投影。投影有误时应在生成任何发布文件之前失败。
            width = model.config.model.hidden_size
            for name in ('identity_acoustic', 'identity_flow'):
                projection = getattr(model, name, None)
                if (not isinstance(projection, nn.Linear) or projection.bias is not None
                        or projection.in_features != width or projection.out_features != width):
                    raise ValueError('声学身份版本1要求同宽且无bias的两个Linear投影')
            if self.acoustic_identity_revision == 2:
                # 层数和形状都取真正的训练模型，不能仅靠manifest冒充新架构。
                layers = getattr(model, 'identity_phonator', None)
                if (not isinstance(layers, nn.ModuleList) or len(layers) != len(model.phonator.layers)
                        or not layers or any(not isinstance(layer, nn.Linear) or layer.bias is not None
                            or layer.in_features != width or layer.out_features != 2 * width
                            for layer in layers)):
                    raise ValueError('声学身份版本2要求逐层完整的同歌手FiLM投影')
                self.identity_film_layers = len(layers)
        elif self.acoustic_identity_revision != 0:
            raise ValueError('未知声学身份版本，拒绝静默导出旧接口')
        self.frozen_speaker, self.vocoder = frozen_speaker, vocoder
        self.expose_source_filter = expose_source_filter
        if expose_source_filter and vocoder is not None:
            raise ValueError('声门参数对外输出与内联声码器不能同时启用')
        self.input_names = tuple(name for name in _BATCH_FIELDS if name != 'speaker_id' or frozen_speaker is None)
        self.input_names += ('condition_f0', 'condition_voiced', 'condition_state')
        if use_flow:
            self.input_names += ('noise',)
        if vocoder is not None and vocoder.has_noise:
            self.input_names += ('vocoder_noise',)
        self.output_names = ('mel', 'f0', 'voiced') + (('waveform',) if vocoder is not None else ())
        if expose_source_filter:
            self.output_names += ('source_filter',)

    def forward(self, *arguments):
        inputs = dict(zip(self.input_names, arguments, strict=True))
        batch = {name: inputs[name] for name in _BATCH_FIELDS if name in inputs}
        if self.frozen_speaker is not None:
            batch['speaker_id'] = torch.full_like(batch['language_id'], self.frozen_speaker)
        result = self.model.render_external(batch, inputs['condition_f0'], inputs['condition_voiced'],
                                            inputs['condition_state'], noise=inputs.get('noise'), steps=self.steps)
        mel, f0, voiced = (result[name] for name in ('mel', 'f0', 'voiced'))
        if self.vocoder is None:
            return ((mel, f0, voiced, result['source_filter']) if self.expose_source_filter
                    else (mel, f0, voiced))
        noise = (inputs['vocoder_noise'],) if self.vocoder.has_noise else ()
        waveform = render_acoustic_waveform(self.vocoder, self.model.wave_source,
            result['source_filter'], mel, f0, voiced, batch['frame_mask'], *noise)
        return mel, f0, voiced, waveform


def prepare_examples(model, examples):
    if model.config.task == 'acoustic':
        for example in examples:
            mask = example['frame_mask']
            pitch = (440. * torch.exp2((example['note_midi'] - 69.) / 12.)).float()
            voiced = mask & (example['mel2ph'] % 3 != 0)
            example['condition_f0'] = torch.where(voiced, pitch, 0.)
            example['condition_voiced'] = voiced
            state = model.neutral_state.expand(*mask.shape, -1).clone()
            state[..., 3] = example['controls'][..., 3]
            # 测试同时覆盖连续声区混合；此处权重仅用于工程数值验收。
            state[..., CONTROL_DIM:CONTROL_DIM + 4] = torch.tensor([.2, .3, .4, .1])
            example['condition_state'] = state
    elif model.config.task in ('variance', 'unified'):
        for example in examples:
            mask = example['frame_mask'][..., None]
            example['registration_mask'] = example['registration_mask'] * mask
            # 多轴满值与显式零都是有效操作，样例不执行sum=1归一化。
            example[REGISTRATION_STRENGTHS] = torch.tensor([1., 1., 0., .6]) * example['registration_mask']
