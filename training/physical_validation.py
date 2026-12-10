"""H 节验证编排：复用八步终点，分块渲染完整目标句，不改训练随机流。"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json

import torch

from basics.config import PROJECT_ROOT, ModelConfig, config_from_dict, project_path
from basics.contract import require_contract
from training.context import loss_frame_mask
from training import waveform_training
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
    if raw.get('training', {}).get('dataset_stage') != config.training.dataset_stage:
        raise CheckpointError('H 验证 ACO 与 VAR 数据阶段不同')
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
        'config_hash': actual, 'weights': 'ema', 'dataset_stage': config.training.dataset_stage}


@torch.no_grad()
def render_validation_phrase(model, output, batch, config, vocoder, *, step=0, sequence=0):
    """用有界声码器块拼回完整目标句；每块读取同一整句相位和噪声切片。

    验证 B=1，前文/SP/音频孔洞不渲染也不计分；32 帧上下文永不跨越这些边界。
    GT 强弱分位由完整有效目标句决定，不由随机抽中的短窗重新定义。
    """
    if batch['frame_mask'].shape[0] != 1:
        raise ValueError('H 物理验证需要逐句 B=1，以保持每句独立分位数')
    visible = waveform_training.audio_visible_mask(batch)
    frames = batch['frame_mask'].shape[1]
    generator = torch.Generator(device=output['mel'].device).manual_seed(
        waveform_training.sampling_seed(config, step, sample_sequence=sequence))
    endpoint = output.get('_validation_endpoints', {}).get(0)
    if endpoint is None:
        coarse = output['coarse_normalized_mel']
        noise = torch.randn(coarse.shape, dtype=coarse.dtype, device=coarse.device, generator=generator)
        endpoint = model.flow.endpoint(coarse, output['flow_hidden'], output['code'],
            batch['frame_mask'], noise, steps=config.model.flow_steps)
    mel = endpoint.float() * config.model.mel_std + config.model.mel_mean
    hop = config.audio['hop_size']
    # MiniNSF 的激励位于前两级上采样网格(64)，最终波形仍为 hop=512；
    # 相位和噪声切片须使用实际 source_hop，不能误当最终音频采样数。
    source_hop = vocoder.generator.upp
    if type(source_hop) is not int or source_hop < 1 or getattr(model.wave_source, 'hop', hop) != hop:
        raise ValueError('H 验证声码器采样网格不一致')
    f0, voiced = output['f0'].float(), output['voiced'] & visible
    # 终点缓存只能节约计算，不能移动声码器噪声。声源使用稳定独立随机流，
    # 无论上方是否消费了 Mel 噪声，固定 step/sequence 都得到相同激励。
    source_seed = (waveform_training.sampling_seed(config, step, sample_sequence=sequence)
        + 32452843) % (2**63 - 1)
    source_generator = torch.Generator(device=mel.device).manual_seed(source_seed)
    source_noise = torch.randn((1, 1, frames * source_hop), device=mel.device,
        dtype=torch.float32, generator=source_generator)
    phase = vocoder.generator.source_phase(f0)
    wave = mel.new_zeros((1, frames * hop), dtype=torch.float32)
    chunk = max(1, round(config.training.waveform_max_seconds * config.audio['sample_rate'] / hop))
    for first, last in waveform_training._runs(visible[0].detach().cpu().tolist()):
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
    from training.physical_metrics import waveform_physical_metrics, state_physical_metrics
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
    mask = loss_frame_mask(batch) & batch.get('audio_frame_mask', batch['frame_mask'])
    hop = config.audio['hop_size']
    samples = mask.shape[1] * hop
    if not samples <= batch['waveform'].shape[1] < samples + hop:
        raise ValueError('H 缓存音频长度与完整 hop 帧数不同')
    # 旧缓存允许录音末尾不足一个 hop 的余数；只统计完整帧，不补零扩充 GT。
    metrics_batch = {**batch, 'waveform': batch['waveform'][:, :samples]}
    waveform = waveform_physical_metrics(predicted, metrics_batch['waveform'], batch['f0'], batch['voiced'],
        mask, sample_rate=config.audio['sample_rate'], hop=hop,
        predicted_f0=generated.get('f0'), predicted_voiced=generated.get('voiced'))
    return {'waveform': waveform, 'state': state_physical_metrics(output, metrics_batch),
        'waveform_loss_support': output.get('_validation_waveform_support')}
