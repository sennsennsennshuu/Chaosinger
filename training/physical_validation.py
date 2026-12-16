"""H 节验证编排：复用八步终点，分块渲染完整目标句，不改训练随机流。"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json

import torch

from basics.config import PROJECT_ROOT, ModelConfig, config_from_dict, project_path
from basics.contract import require_contract
from training import waveform_training
from training.transfer import final_stage
from training.physical_metrics import (_batch_integer, _complete_hops, _metric_frame_mask,
    _observation_mask, state_physical_metrics, waveform_physical_metrics)
from utils.checkpoint import CheckpointError, read_checkpoint, resolve_checkpoint_reference


def load_validation_acoustic(config, tables, device, *, engineering=False):
    """VAR 仅用显式指定且身份匹配的 ACO 验证；不能把状态代理冒充波形观测。"""
    reference = config.training.validation_acoustic_checkpoint
    if config.task != 'variance' or reference is None:
        return None, None
    path, digest = resolve_checkpoint_reference(reference)
    payload = read_checkpoint(path.relative_to(PROJECT_ROOT))
    require_contract(payload.get('state_contract'))
    if payload.get('task') != 'acoustic' or payload.get('tables') != tables:
        raise CheckpointError('H 验证 ACO 任务或完整身份表不同')
    raw = payload.get('config')
    if not isinstance(raw, dict) or raw.get('task') != 'acoustic' or raw.get('schema_version') != 3:
        raise CheckpointError('H 验证 ACO 缺少完整 schema3 声学配置')
    actual = hashlib.sha256(json.dumps(raw, sort_keys=True, ensure_ascii=False,
        allow_nan=False).encode('utf-8')).hexdigest()
    if payload.get('config_hash') != actual:
        raise CheckpointError('H 验证 ACO 保存配置摘要不符')
    stage = final_stage(config.training)
    if raw.get('training', {}).get('dataset_stage') != stage:
        raise CheckpointError('H 验证两阶段必须固定使用最终阶段的 ACO')
    if type(payload.get('step')) is not int or payload['step'] < (0 if engineering else 1):
        raise CheckpointError('H 正式验证必须使用已训练的 ACO')
    if not engineering:
        approval_path = path.parent / 'accepted.json'
        approval = json.loads(approval_path.read_text(encoding='utf-8')) if approval_path.is_file() else {}
        if approval.get('accepted') is not True or approval.get('sha256') != digest:
            raise CheckpointError('H 验证 ACO 未通过绑定当前权重 SHA 的验收')
        acoustic_config = config_from_dict(raw)
    else:
        # 内部小结构只能来自显式工程测试；不生成可启动的小模型 YAML。
        acoustic_config = deepcopy(config)
        acoustic_config.task = 'acoustic'
        acoustic_config.model = ModelConfig(**raw['model'])
        acoustic_config.audio = deepcopy(raw['audio'])
    if acoustic_config.audio != config.audio:
        raise CheckpointError('H 验证 ACO 的音频网格不同')
    from training.runner import _build, Trainer
    model = _build(acoustic_config, tables).to(device).eval().requires_grad_(False)
    weights = payload.get('ema')
    Trainer._validate_weights(weights, model.state_dict(), 'H validation ACO EMA')
    model.load_state_dict(weights, strict=True)
    return model, {'checkpoint': path.relative_to(PROJECT_ROOT).as_posix(), 'sha256': digest,
        'config_hash': actual, 'weights': 'ema', 'dataset_stage': stage}


@torch.no_grad()
def render_validation_phrase(model, output, batch, config, vocoder, *, step=0, sequence=0):
    """用有界声码器块拼回完整目标句；每块读取同一整句相位和噪声切片。

    验证 B=1，前文/SP/音频孔洞不渲染也不计分；32 帧上下文永不跨越这些边界。
    GT 强弱分位由完整有效目标句决定，不由随机抽中的短窗重新定义。
    """
    visible = waveform_training.audio_visible_mask(batch)
    if visible.shape[0] != 1:
        raise ValueError('H 物理验证需要逐句 B=1，以保持每句独立分位数')
    hop = config.audio['hop_size']
    wave = output['mel'].new_zeros((1, visible.shape[1] * hop), dtype=torch.float32)
    runs = list(waveform_training._runs(visible[0]))
    if not runs:
        return wave
    # 必须在与掩码做逐元素运算之前检查，避免一帧条件被广播到整句。
    pitch, voicing = output['f0'], output['voiced']
    if (not isinstance(pitch, torch.Tensor) or not pitch.is_floating_point()
            or not isinstance(voicing, torch.Tensor) or voicing.dtype != torch.bool
            or pitch.shape != visible.shape or voicing.shape != visible.shape
            or pitch.device != visible.device or voicing.device != visible.device):
        raise ValueError('H 渲染需要与 frame_mask 同形同设备的浮点 f0 和 bool voiced')
    voiced = voicing & visible
    # 与 coupled 的 B=1 路径共用最后一个真实谱面位置和乐句种子。
    # 仅裁尾部 padding，前文、内部孔洞及有谱无音频的尾段仍保留原位置。
    frames = int(batch['frame_mask'][0].nonzero()[-1, 0]) + 1
    score = batch['frame_mask'][:, :frames]
    # MiniNSF 先向下一帧线性扫频再累加相位。清音和谱面孔洞取零，
    # 有谱无录音处保留有限的有声 F0，避免跨孔洞传播 NaN 或截断扫频。
    f0 = pitch[:, :frames].float()
    finite = torch.isfinite(f0)
    if (voiced[:, :frames] & ~finite).any():
        raise FloatingPointError('H 渲染有效有声帧的预测 F0 含 NaN/Inf')
    f0 = torch.where(score & voicing[:, :frames] & finite, f0, 0.)
    endpoint = output.get('_validation_endpoints', {}).get(0)
    if endpoint is None:
        coarse = output['coarse_normalized_mel'][:, :frames]
        generator = torch.Generator(device=coarse.device).manual_seed(
            waveform_training.sampling_seed(config, step, sample_sequence=sequence, phrase_index=0))
        noise = torch.randn(coarse.shape, dtype=coarse.dtype, device=coarse.device, generator=generator)
        endpoint = model.flow.endpoint(coarse, output['flow_hidden'][:, :frames],
            output['code'][:, :frames], score, noise, steps=config.model.flow_steps)
    mel = endpoint.float() * config.model.mel_std + config.model.mel_mean
    # MiniNSF 的激励位于前两级上采样网格(64)，最终波形仍为 hop=512；
    # 相位和噪声切片须使用实际 source_hop，不能误当最终音频采样数。
    source_hop = vocoder.generator.upp
    if type(source_hop) is not int or source_hop < 1 or getattr(model.wave_source, 'hop', hop) != hop:
        raise ValueError('H 验证声码器采样网格不一致')
    # 终点缓存只能节约计算，不能移动声码器噪声。声源使用稳定独立随机流，
    # 无论上方是否消费了 Mel 噪声，固定 step/sequence 都得到相同激励。
    source_seed = (waveform_training.sampling_seed(config, step, sample_sequence=sequence)
        + 32452843) % (2**63 - 1)
    source_generator = torch.Generator(device=mel.device).manual_seed(source_seed)
    source_noise = torch.randn((1, 1, frames * source_hop), device=mel.device,
        dtype=torch.float32, generator=source_generator)
    phase = vocoder.generator.source_phase(f0)
    chunk = max(1, round(config.training.waveform_max_seconds * config.audio['sample_rate'] / hop))
    for first, last in runs:
        for start in range(first, last, chunk):
            end = min(last, start + chunk)
            a, b = waveform_training.window_context(visible[0], start, end)
            with torch.autocast(device_type=mel.device.type, enabled=False):
                piece = waveform_training.render_acoustic_waveform(vocoder, model.wave_source,
                    output['source_filter'][:, a:b].float(), mel[:, a:b], f0[:, a:b],
                    voiced[:, a:b], visible[:, a:b], source_noise[:, :, a * source_hop:b * source_hop],
                    phase=phase[:, :, a * source_hop:b * source_hop])
            wave[:, start * hop:end * hop] = piece[:, (start - a) * hop:(end - a) * hop]
    return wave


@torch.no_grad()
def validation_physical_metrics(model, output, batch, config, vocoder, *, acoustic=None,
                                step=0, sequence=0):
    """始终报告 GT 与可观测状态；有声学链时才报告真实预测波形。"""
    mask = _metric_frame_mask(batch)
    for key in ('sample_rate', 'hop_size'):
        if _batch_integer(batch, key, config.audio[key]) != config.audio[key]:
            raise ValueError(f'H 缓存 {key} 与验证音频网格不同')
    hop = config.audio['hop_size']
    target = _complete_hops(batch['waveform'], mask, hop)
    # 独立清浊可靠时，即使 F0 缺测仍参与 RMS 分层。仅拒绝覆盖缺测
    # 音高的 GT 周期和谐波窗，预测端保持自身的音高与清浊支持域。
    pitch = batch['f0']
    if pitch.shape != mask.shape:
        raise ValueError('f0 必须与 frame_mask 同形，禁止广播')
    if 'f0_mask' in batch:
        pitch = pitch.masked_fill(~_observation_mask(batch, 'f0_mask'), 0.)
    predicted, generated = None, output
    if config.task == 'acoustic':
        predicted = render_validation_phrase(model, output, batch, config, vocoder,
            step=step, sequence=sequence)
    elif acoustic is not None:
        conditioned = {**batch, 'condition_state': output['state'],
            'condition_f0': output['f0'], 'condition_voiced': output['voiced']}
        generated = acoustic(conditioned)
        predicted = render_validation_phrase(acoustic, generated, batch, acoustic.config,
            vocoder, step=step, sequence=sequence)
    metrics_batch = {**batch, 'waveform': target, 'hop_size': hop}
    waveform = waveform_physical_metrics(predicted, target, pitch, batch['voiced'],
        mask, sample_rate=config.audio['sample_rate'], hop=hop,
        predicted_f0=generated.get('f0'), predicted_voiced=generated.get('voiced'))
    return {'waveform': waveform, 'state': state_physical_metrics(output, metrics_batch),
        'waveform_loss_support': output.get('_validation_waveform_support')}
