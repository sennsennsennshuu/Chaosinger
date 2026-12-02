"""从正式 EMA 快照补写固定 ACO 媒体，复用正式条件和实际生成路径。"""
from __future__ import annotations

import torch

from utils.checkpoint import preserve_rng_state


def _fixed_preview_batch(batch, remaining):
    """只对真正展示的前 N 句推理，保留原补齐长度及每句完整上下文。

    全量验证的批预算可以达到48句，但媒体只有固定5句。这里仅裁剪批维，
    不截取时间轴，不重排样本，也不改变任何训练或全量验证的 DataLoader。
    条件缓存的逐句元数据和长度字段必须与张量一起裁剪。
    """
    if type(remaining) is not int or remaining < 1:
        raise ValueError('待展示样本数必须为正整数')
    size = len(batch['frame_lengths'])
    if size <= remaining:
        return batch
    selected = {}
    for name, value in batch.items():
        if isinstance(value, torch.Tensor) and value.ndim and value.shape[0] == size:
            selected[name] = value[:remaining]
        elif isinstance(value, (list, tuple)) and len(value) == size:
            selected[name] = value[:remaining]
        else:
            selected[name] = value
    return selected


def publish_acoustic_previews(runner, batch, auxiliary, diffusion, index):
    """同条件下生成 aux/diff，直接取缓存原录音作为 gt，不重跑目标波形。"""
    from modules.neural.acoustic_waveform import render_acoustic_waveform
    from modules.neural.source_filter import SourceFilter
    from modules.vocoders.pc_nsf import PCNSFHiFiGAN
    from training.validation_previews import mel_error_image, vocal_state_previews
    from utils.audio import AudioSpec
    from utils.checkpoint import contained_path

    config, settings = runner.config, runner.config.training
    rate, hop = config.audio['sample_rate'], config.audio['hop_size']
    if settings.val_with_vocoder and runner.preview_vocoder is None:
        runner.preview_vocoder = PCNSFHiFiGAN(contained_path(config.vocoder_checkpoint),
                                            AudioSpec.from_config(config.audio), device='cpu')
    source = SourceFilter(rate, hop, revision=config.model.source_filter_revision)
    for local in range(min(len(batch['frame_lengths']), settings.num_valid_plots - index)):
        frames = int(batch['frame_lengths'][local])
        reference = batch['mel'][local, :frames].detach().float().cpu()
        aux_mel = auxiliary['mel'][local, :frames].detach().float().cpu()
        diff_mel = diffusion['mel'][local, :frames].detach().float().cpu()
        valid = batch['frame_mask'][local, :frames].detach().cpu()
        tag, step = f'sample_{index:02d}', runner.progress['step']
        if settings.val_with_vocoder:
            if 'waveform' not in batch:
                raise ValueError('ACO 的 gt 必须来自原录音；此批缺少正式波形缓存')
            sounds = {}
            for label, prediction, mel in (('aux', auxiliary, aux_mel), ('diff', diffusion, diff_mel)):
                # 两路使用相同的起始随机状态，防止声码器噪声混淆路径对比。
                with preserve_rng_state():
                    sounds[label] = render_acoustic_waveform(runner.preview_vocoder, source,
                        prediction['source_filter'][local:local + 1, :frames].detach().float().cpu(),
                        mel[None], prediction['f0'][local:local + 1, :frames].detach().float().cpu(),
                        prediction['voiced'][local:local + 1, :frames].detach().cpu(), valid[None])[0]
            runner.tensorboard.log_acoustic_preview(tag, step, reference_mel=reference,
                auxiliary_mel=aux_mel, diffusion_mel=diff_mel,
                reference_audio=batch['waveform'][local, :frames * hop].detach().cpu(),
                auxiliary_audio=sounds['aux'], diffusion_audio=sounds['diff'], sample_rate=rate,
                flow_active=config.loss.flow > 0. and step >= config.loss.flow_start_step)
        else:
            runner.tensorboard.log_spectrogram_pair(f'preview/{tag}/aux_mel', reference, aux_mel, step)
            runner.tensorboard.log_spectrogram_pair(f'preview/{tag}/diff_mel', reference, diff_mel, step)
        for label, mel in (('aux', aux_mel), ('diff', diff_mel)):
            runner.tensorboard.log_image(f'preview/{tag}/{label}_mel_absolute_error_0_to_30_db',
                                         mel_error_image(reference, mel, valid), step)
        vocal_state_previews(runner.tensorboard, f'preview/{tag}', step,
            diffusion['state'][local, :frames].detach().float().cpu().numpy(),
            valid.numpy(), hop / rate, source='ACO applied state')
        index += 1
    return index


def collect_acoustic_previews(runner):
    """只取原验证顺序的前 N 条，不优化权重、不重新跑完整验证。"""
    from training.runner import FrameBatchSampler, PRIOR_INPUT_KEYS, _autocast, _seed_everything, _to_device
    from training.split_validation import _CONDITIONS, attach_conditions

    config, step = runner.config, runner.progress['step']
    settings = config.training
    if (config.task != 'acoustic' or runner.progress['microstep'] != 0
            or not runner.tensorboard.media_due(step)):
        raise ValueError('补媒体必须使用完整优化步的 ACO 快照及明确的媒体节点')
    sampler = FrameBatchSampler(runner.prepared.lengths['valid'], settings.max_batch_frames,
                                settings.max_batch_size, settings.seed, shuffle=False)
    was_training = runner.model.training
    index = 0
    try:
        with preserve_rng_state(), runner.ema.apply(runner.model), torch.inference_mode():
            _seed_everything(settings.seed)
            runner.model.eval()
            if settings.num_valid_plots:
                with runner._batches('valid', sampler) as source:
                    for count, cpu_batch in enumerate(source):
                        cpu_batch = _fixed_preview_batch(cpu_batch, settings.num_valid_plots - index)
                        batch = _to_device(cpu_batch, runner.device)
                        with _autocast(config, runner.device):
                            free, _ = attach_conditions(runner, batch, step, predicted=True)
                            allowed = PRIOR_INPUT_KEYS.union(_CONDITIONS)
                            free = {key: value for key, value in free.items() if key in allowed}
                            auxiliary = runner.model.infer(free, seed=settings.seed + count, use_flow=False)
                            # diff 始终是实际 Reflow 路线。初期尚未训练时在收据中明示，
                            # 不能拿 aux 的拷贝伪装成已执行扩散的试听。
                            prediction = runner.model.infer(free, seed=settings.seed + count, use_flow=True)
                        index = publish_acoustic_previews(runner, batch, auxiliary, prediction, index)
                        sampler.commit()
                        if index >= settings.num_valid_plots:
                            break
        return {'step': step, 'samples': index,
                'weights': 'ema' if runner.ema.shadow is not None else 'model',
                'route': 'predicted_conditions', 'optimizer_steps': 0}
    finally:
        runner.model.train(was_training)
