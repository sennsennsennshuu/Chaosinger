"""纯 v3 三图包装；物理编码、声门相位和八步 Flow 均直接复用训练模型。"""
from __future__ import annotations

import torch
from torch import nn

from basics.contract import STATE_NAMES
from modules.neural.acoustic_waveform import render_acoustic_waveform

# 显式提供 token 音符，确保时长预测不依赖尚未布局的逐帧 mel2ph。
BATCH_FIELDS = ('tokens', 'speaker_id', 'language_id', 'speaker_strength',
                'token_note_midi', 'token_note_rest', 'mel2ph', 'frame_mask',
                'note_midi', 'note_rest', 'note_phase', 'phone_phase', 'note_duration')
OVERRIDE_FIELDS = ('state', 'state_mask')


class VarianceGraph(nn.Module):
    """VAR 同图提供时长、实际送入 ACO 的32维状态及具名物理读出。"""
    output_names = ('durations', 'f0', 'voiced', 'condition_state') + tuple(
        name for name in STATE_NAMES if name not in ('f0', 'voiced')) + (
        'vibrato_phase', 'oral_polarity_logits')

    def __init__(self, model, frozen_speaker: int | None = None):
        super().__init__()
        self.model = model
        self.frozen_speaker = frozen_speaker
        batch_fields = tuple(name for name in BATCH_FIELDS if frozen_speaker is None or name != 'speaker_id')
        self.input_names = batch_fields + ('duration_score',) + OVERRIDE_FIELDS

    def forward(self, *arguments):
        inputs = dict(zip(self.input_names, arguments, strict=True))
        batch = {name: inputs[name] for name in BATCH_FIELDS if name in inputs}
        if self.frozen_speaker is not None:
            # 冻结单声线模式与 v2 一致：从图输入移除 speaker_id，内部固定路由到第 0 行。
            batch['speaker_id'] = torch.full((inputs['tokens'].shape[0],), self.frozen_speaker,
                                             dtype=torch.long, device=inputs['tokens'].device)
        batch['duration_score'] = inputs['duration_score']
        result = self.model.predict(batch, {name: inputs[name] for name in OVERRIDE_FIELDS})
        # 不重编码、不重新归一化，condition_state就是模型本次最终状态。
        return tuple(result[name] for name in self.output_names)


class AcousticGraph(nn.Module):
    """ACO 严格接收上游物理条件和显式 Mel 噪声，八步终点与原生推理相同。"""
    output_names = ('mel', 'f0', 'voiced', 'source_filter',
                    'macro_pos_env', 'macro_neg_env', 'macro_rms_env')

    def __init__(self, model, frozen_speaker: int | None = None, *, steps: int | None = None):
        super().__init__()
        self.model = model
        self.frozen_speaker = frozen_speaker
        if model.config.model.flow_steps != 8 or model.config.model.source_filter_revision != 3:
            raise ValueError('v3导出要求真实八步Flow与声门revision3')
        self.steps = 8 if steps is None else int(steps)
        if type(self.steps) is not int or not 1 <= self.steps <= 64:
            raise ValueError('ONNX 固定 flow 积分步数 steps 必须为 1..64 的整数')
        batch_fields = tuple(name for name in BATCH_FIELDS if frozen_speaker is None or name != 'speaker_id')
        self.input_names = batch_fields + ('condition_f0', 'condition_voiced', 'condition_state', 'noise')

    def forward(self, *arguments):
        inputs = dict(zip(self.input_names, arguments, strict=True))
        batch = {name: inputs[name] for name in BATCH_FIELDS if name in inputs}
        if self.frozen_speaker is not None:
            batch['speaker_id'] = torch.full((inputs['tokens'].shape[0],), self.frozen_speaker,
                                             dtype=torch.long, device=inputs['tokens'].device)
        result = self.model.render_external(batch,
            inputs['condition_f0'], inputs['condition_voiced'], inputs['condition_state'],
            noise=inputs['noise'], steps=self.steps)
        return tuple(result[name] for name in self.output_names)


class VocoderGraph(nn.Module):
    """噪声固定为[B,1,T*upp]，与训练共用唯一波形渲染函数。"""
    input_names = ('mel', 'f0', 'voiced', 'frame_mask', 'source_filter', 'vocoder_noise')
    output_names = ('waveform',)

    def __init__(self, vocoder, source_filter):
        super().__init__()
        self.vocoder = vocoder
        self.source_filter = source_filter
        if source_filter.revision != 3:
            raise ValueError('v3声码器图拒绝旧微观激励接口')

    def forward(self, *arguments):
        inputs = dict(zip(self.input_names, arguments, strict=True))
        return render_acoustic_waveform(self.vocoder, self.source_filter,
            inputs['source_filter'], inputs['mel'], inputs['f0'], inputs['voiced'],
            inputs['frame_mask'], inputs['vocoder_noise'])
