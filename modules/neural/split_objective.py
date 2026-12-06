"""按职责分别计量预测误差、声学重建与有条件的声学代理。"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from basics.controls import CONTROL_DIM, CONTROL_NAMES
from basics.masking import acoustic_supervision_mask, supervision_mask
from modules.neural.articulation_objective import articulation_direction
from modules.neural.objective import masked_mean, warmup
from modules.neural.variance_refinement import proxy_spread_loss


def voicing_loss(logits, voiced, mask, clear_share=.5):
    """按两类分别归一，批内只有一类时直接保留该类的平均损失。"""
    positive = mask & voiced
    negative = mask & ~voiced
    positive_loss = masked_mean(F.softplus(-logits.float()), positive)
    negative_loss = masked_mean(F.softplus(logits.float()), negative)
    p = (1. - clear_share) * positive.any().float()
    q = clear_share * negative.any().float()
    return (p * positive_loss + q * negative_loss) / (p + q).clamp_min(1e-6)


_BREATHINESS = CONTROL_NAMES.index('breathiness')
_BRIGHTNESS = CONTROL_NAMES.index('resonance_brightness')


def acoustic_direction(state, batch):
    """从同音素的稳定有声段获取弱序关系，只给明暗与气声轴提供训练方向。"""
    measured = batch['analysis_acoustic'].float()
    supported = batch['analysis_acoustic_valid']
    quality = batch['analysis_acoustic_quality'].float()
    # 当前预处理包含四段谐波与栅格间能量。选择对 16 kHz 原通带较稳健的
    # 6–8 及 8–12 kHz；相对差值 dB 消除整体增益的一阶影响。
    first_band, second_band, first_inter = 1, 2, 5
    brightness_db = measured[..., second_band] - measured[..., first_band]
    aspiration_db = measured[..., first_inter] - measured[..., first_band]
    same_phone = (batch['mel2ph'][:, 1:] == batch['mel2ph'][:, :-1]) & (batch['mel2ph'][:, 1:] > 0)
    # 两端均保留原有声标签并有独立周期共识，排除清辅音、休止和起音边界。
    voiced = (supervision_mask(batch) & batch['voiced'] & ~batch['note_rest']
              & batch['analysis_masks'][..., 4] & (batch['phone_phase'] > .12) & (batch['phone_phase'] < .88))
    # 保持相近 F0，避免由谐波在频带边缘移位造成与声乐方向无关的差值。
    log_pitch = batch['f0'].float().clamp_min(1.).log2()
    paired = same_phone & voiced[:, 1:] & voiced[:, :-1] & (log_pitch.diff(dim=1).abs() < (35. / 1200.))

    def rank(delta_target, axis, a, b):
        support = voiced & supported[..., a] & supported[..., b]
        confidence = torch.minimum(quality[..., a], quality[..., b])
        weight = (paired & support[:, 1:] & support[:, :-1] & (delta_target.abs() >= 2.)).float()
        weight = weight * torch.minimum(confidence[:, 1:], confidence[:, :-1])
        # 有方向证据时要求小幅一致变化；标签来源和置信度不会变成控制真值。
        delta_state = state[..., axis].float().diff(dim=1)
        directional = F.relu(.02 - delta_target.sign() * delta_state)
        return (directional * weight).sum() / weight.sum().clamp_min(1.), (weight > 0).sum()

    brightness, brightness_count = rank(brightness_db.diff(dim=1), _BRIGHTNESS, first_band, second_band)
    aspiration, aspiration_count = rank(aspiration_db.diff(dim=1), _BREATHINESS, first_band, first_inter)
    return .5 * (brightness + aspiration), brightness_count, aspiration_count


class SplitObjective(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config

    def forward(self, output, batch, step):
        if self.config.task == 'variance':
            total, metrics = self.variance(output, batch, step)
        else:
            total, metrics = self.acoustic(output, batch, step)
        return total, {name: value.detach() for name, value in dict(metrics, total=total).items()}

    def variance(self, output, batch, step):
        cfg = self.config.loss
        valid = supervision_mask(batch) & ~batch['note_rest']
        consensus = valid & batch['analysis_masks'][..., 3]
        pitched = supervision_mask(batch) & batch['voiced'] & ~batch['note_rest']
        # 所有原有声帧仍由原实唱 F0 监督，乐谱 MIDI 保持原值。
        expected = 1200. * torch.log2(batch['f0'].float().clamp_min(1.) / 440.) - (batch['note_midi'].float() - 69.) * 100.
        pitch = masked_mean(F.smooth_l1_loss(output['pitch_cents'] / 100., expected / 100., reduction='none'), pitched)
        refinement_metrics = {}
        vibrato_losses, vibrato_metrics, decomposed = {}, {}, {}
        if any((cfg.variance_vibrato_residual, cfg.variance_vibrato_extent,
                cfg.variance_vibrato_rate, cfg.variance_vibrato_rate_health)):
            from modules.neural.vibrato_evidence import observations, phase_invariant_losses
            obs = observations(batch, self.config.audio['hop_size'] / self.config.audio['sample_rate'])
            vibrato_losses, vibrato_metrics = phase_invariant_losses(output, obs,
                beta=cfg.variance_pitch_beta, parameter_beta=cfg.variance_vibrato_parameter_beta,
                target_revision=cfg.variance_vibrato_target_revision,
                balance_revision=cfg.variance_vibrato_balance_revision,
                speaker_ids=batch['speaker_id'] if cfg.variance_vibrato_balance_revision == 2 else None,
                healthy_rate_lower_hz=5., healthy_rate_upper_hz=6.)
            decomposed = {'smooth_cents': obs['smooth_cents'],
                          'smooth_mask': obs['smooth_supported_frames'],
                          'base_slide_cents': output['base_cents'] + output['transition_cents']}
        pitch_delta = None
        if cfg.variance_pitch_revision == 1:
            from modules.neural.variance_refinement import pitch_refinement_losses
            pitch, pitch_delta, refinement_metrics = pitch_refinement_losses(
                output['pitch_cents'], batch,
                seconds_per_frame=self.config.audio['hop_size'] / self.config.audio['sample_rate'],
                pitch_beta=cfg.variance_pitch_beta, **decomposed)
        voicing = voicing_loss(output['voiced_logits'], batch['voiced'], valid, cfg.clear_voice_loss_share)
        duration = masked_mean((output['duration_logits'].float() - torch.log1p(batch['token_durations'].float())).square(),
                               batch['token_mask'])
        # 代理有独立的预测头，只以共享表示参与清浊学习，不取代任何原清浊或 F0 标签。
        soft_voice = F.binary_cross_entropy_with_logits(
            output['periodicity_logits'], batch['analysis_scores'][..., 4].float(), reduction='none')
        proxy_voice = masked_mean(soft_voice, consensus)
        signal_mask = batch['analysis_acoustic_valid'] & batch['frame_mask'].unsqueeze(-1)
        measured = batch['analysis_acoustic'].float()
        scaled = torch.cat((2. * measured[..., :1] - 1., (measured[..., 1:] + 65.) / 25.), -1)
        quality = batch['analysis_acoustic_quality'].float() * signal_mask
        error = F.smooth_l1_loss(output['proxy'], scaled, reduction='none')
        proxy = (error * quality).sum() / quality.sum().clamp_min(1.)
        # 防止可观测状态的代理预测退化成常量。只对有足够参考变化的
        # 代理通道施加轻量尺度下界，不把任意胸/头/混/假或起音类别强制分散。
        anti_collapse = proxy_spread_loss(output['proxy'], scaled, quality,
            revision=getattr(cfg, 'variance_spread_revision', 0))
        state = output['state'][..., :CONTROL_DIM]
        adjacent = batch['frame_mask'][:, 1:] & batch['frame_mask'][:, :-1]
        smoothness = masked_mean(state.diff(dim=1).square(), adjacent)
        # 四轴只做各自时间一致性，既不互斥，也不人为指定胸/头/混/假标签。
        smoothness = smoothness + masked_mean(output['state'][..., 12:16].diff(dim=1).square(), adjacent)
        proxy_scale = warmup(step, cfg.proxy_start_step, cfg.proxy_warmup_steps)
        total = (cfg.pitch * pitch + cfg.voicing * voicing + cfg.duration * duration
                 + proxy_scale * (cfg.proxy_voicing * proxy_voice + cfg.acoustic_proxy * proxy
                                  + cfg.proxy_anti_collapse * anti_collapse)
                 + cfg.state_smoothness * smoothness)
        metrics = {'prior_pitch': pitch, 'prior_voicing': voicing, 'duration': duration,
                   'periodicity_proxy': proxy_voice, 'acoustic_proxy': proxy,
                   'proxy_anti_collapse': anti_collapse, 'state_smoothness': smoothness,
                   'proxy_scale': total.new_tensor(proxy_scale), 'periodicity_known_frames': consensus.sum(),
                   'voicing_supervised_frames': valid.sum()}
        if vibrato_losses:
            # base_slide已经在主pitch原分母内计量；这里只记录诊断，绝不重复
            # 叠加，更不能保留支持帧原逐帧相位惩罚把extent再次压回零。
            total = total + (cfg.variance_vibrato_residual * vibrato_losses['residual_fit']
                + cfg.variance_vibrato_extent * vibrato_losses['extent']
                + cfg.variance_vibrato_rate * vibrato_losses['rate']
                + cfg.variance_vibrato_rate_health * vibrato_losses['rate_health'])
            metrics.update({f'vibrato_{name}': value for name, value in vibrato_losses.items()})
            metrics.update(vibrato_metrics)
        if cfg.variance_state_anchor > 0.:
            anchor = batch['variance_state_anchor'].detach().float()
            if anchor.shape != output['state'].shape:
                raise ValueError('冻结状态锚必须与完整19维输出同形，禁止广播替代')
            from modules.neural.registration_objective import bernoulli_anchor_loss
            from basics.controls import require_registration_compatible
            require_registration_compatible(batch.get('registration_control'))
            # 只有显式匹配的新教师锚可用；缺失标签仍保持未知，不推断物理类别。
            other_predicted = torch.cat((output['state'][..., :10], output['state'][..., 16:]), -1).float()
            other_expected = torch.cat((anchor[..., :10], anchor[..., 16:]), -1)
            anchor_loss = masked_mean((other_predicted - other_expected).square(), batch['frame_mask'])
            axis_mask = batch.get('registration_anchor_mask', batch['frame_mask'][..., None].expand_as(anchor[..., 12:16]))
            registration = bernoulli_anchor_loss(output['registration_logits'], anchor[..., 12:16], axis_mask)
            anchor_loss = anchor_loss + registration
            metrics['registration_anchor_consistency'] = registration
            total = total + cfg.variance_state_anchor * anchor_loss
            metrics['variance_state_anchor'] = anchor_loss
        if pitch_delta is not None:
            total = total + cfg.variance_pitch_delta * pitch_delta
            metrics.update(pitch_delta=pitch_delta, **refinement_metrics)
        if cfg.variance_duration_ratio > 0.:
            from modules.neural.variance_refinement import duration_note_ratio_loss
            ratio, ratio_metrics = duration_note_ratio_loss(output['duration_logits'], batch,
                seconds_per_frame=self.config.audio['hop_size'] / self.config.audio['sample_rate'])
            total = total + cfg.variance_duration_ratio * ratio
            metrics.update(duration_note_ratio=ratio, **ratio_metrics)
        if cfg.proxy_direction > 0.:
            direction, brightness_count, aspiration_count = acoustic_direction(state, batch)
            total = total + proxy_scale * cfg.proxy_direction * direction
            metrics.update(proxy_direction=direction, brightness_direction_pairs=brightness_count,
                           breathiness_direction_pairs=aspiration_count)
        if cfg.articulation_direction > 0.:
            scale = cfg.articulation_direction * warmup(step, cfg.articulation_start_step, cfg.articulation_warmup_steps)
            # 约 80 ms 跨度穿过状态头的帧步距，同时限制在同一个持续元音内。
            dt = self.config.audio['hop_size'] / self.config.audio['sample_rate']
            reference, details = articulation_direction(state, batch, seconds_per_frame=dt)
            total = total + scale * reference
            metrics.update(articulation_direction=reference, articulation_weight=total.new_tensor(scale), **details)
        return total, metrics

    def acoustic(self, output, batch, step):
        cfg = self.config.loss
        target = (batch['mel'].float() - self.config.model.mel_mean) / self.config.model.mel_std
        mel = masked_mean((output['normalized_mel'].float() - target).abs(), acoustic_supervision_mask(batch))
        flow = output['flow_loss']
        flow_scale = cfg.flow * warmup(step, cfg.flow_start_step, cfg.flow_warmup_steps)
        total = cfg.prior_mel * mel + flow_scale * flow
        metrics = {'prior_mel': mel, 'flow': flow, 'flow_weight': total.new_tensor(flow_scale),
                   'acoustic_supervised_frames': batch['frame_mask'].sum()}
        if 'waveform_loss' in output:
            part, waveform_metrics = self.waveform_term(output, step, reference=total)
            total = total + part
            metrics.update(waveform_metrics)
        # 默认关闭时完全跳过补充项，不追加零项或监控键，保持旧 total 的
        # 运算顺序、dtype 与 metrics 接口；缺少新字段的旧配置也走原路径。
        if getattr(cfg, 'low_energy_mel', 0.) > 0.:
            from modules.neural.low_energy_objective import low_energy_mel_loss

            low_energy, low_energy_frames = low_energy_mel_loss(
                output['normalized_mel'], batch['mel'], acoustic_supervision_mask(batch),
                mel_mean=self.config.model.mel_mean, mel_std=self.config.model.mel_std,
                logmel_threshold=getattr(cfg, 'low_energy_logmel_threshold', -8.))
            # 仅增加独立的组内重建权重，不替换普通 Mel/Flow/波形监督，
            # 不改变它们的梯度边界。日程沿用项目已有 warmup 的起步约定。
            low_energy_scale = cfg.low_energy_mel * warmup(
                step, getattr(cfg, 'low_energy_start_step', 0),
                getattr(cfg, 'low_energy_warmup_steps', 0))
            total = total + low_energy_scale * low_energy
            metrics.update(low_energy_mel=low_energy,
                           low_energy_weight=total.new_tensor(low_energy_scale),
                           low_energy_frames=low_energy_frames)
        if (getattr(cfg, 'singing_texture', 0.) > 0.
                and step >= cfg.singing_texture_start_step):
            from modules.neural.singing_texture import singing_texture_loss

            texture = singing_texture_loss(
                output['normalized_mel'], batch['mel'], acoustic_supervision_mask(batch),
                batch['voiced'], audio=self.config.audio, mel_mean=self.config.model.mel_mean,
                mel_std=self.config.model.mel_std, frequency_hz=cfg.singing_texture_frequency_hz,
                window_frames=cfg.singing_texture_window_frames)
            texture_scale = cfg.singing_texture * warmup(
                step, cfg.singing_texture_start_step, cfg.singing_texture_warmup_steps)
            total = total + texture_scale * texture['loss']
            metrics.update(singing_texture=texture['loss'].detach(),
                           singing_texture_weight=total.new_tensor(texture_scale),
                           singing_high_frequency_envelope=texture['envelope'],
                           singing_spectral_contrast=texture['contrast'],
                           singing_temporal_modulation=texture['modulation'])
        if (getattr(cfg, 'singing_structure', 0.) > 0.
                and step >= cfg.singing_structure_start_step):
            from modules.neural.singing_structure import singing_structure_loss

            structure = singing_structure_loss(
                output['normalized_mel'], batch['mel'], acoustic_supervision_mask(batch),
                batch['voiced'], batch['mel2ph'], audio=self.config.audio,
                mel_mean=self.config.model.mel_mean, mel_std=self.config.model.mel_std)
            structure_scale = cfg.singing_structure * warmup(
                step, cfg.singing_structure_start_step, cfg.singing_structure_warmup_steps)
            total = total + structure_scale * structure['loss']
            metrics.update(singing_structure=structure['loss'].detach(),
                           singing_structure_weight=total.new_tensor(structure_scale),
                           singing_structure_temporal=structure['temporal'],
                           singing_structure_crossband=structure['crossband'],
                           singing_structure_midband=structure['midband'])
        # 版本化的一阶终点代理，与部署八步Heun不是同一目标。
        # 原flow槽位及其权重保持原义，代理在总目标里只独立加一次，不再乘flow权重。
        # compute_flow=False的诊断或尚未开始的日程不会创建此项；默认关闭时
        # 不新增零项和监控键，也不改变已有Mel/Flow/source_only的运算次序。
        if (getattr(cfg, 'flow_velocity_terminal', 0.) > 0.
                and 'flow_velocity_terminal' in output):
            terminal = output['flow_velocity_terminal']
            terminal_scale = cfg.flow_velocity_terminal * warmup(
                step, cfg.flow_velocity_terminal_start_step, cfg.flow_velocity_terminal_warmup_steps)
            total = total + terminal_scale * terminal['terminal_proxy_loss']
            metrics.update(flow_velocity_terminal=terminal['terminal_proxy_low_energy_l1'],
                           flow_velocity_terminal_weight=total.new_tensor(terminal_scale),
                           flow_velocity_terminal_frames=terminal['terminal_proxy_low_energy_frames'],
                           flow_velocity_terminal_bins=terminal['terminal_proxy_low_energy_bins'])
            if getattr(cfg, 'flow_velocity_terminal_revision', 1) != 1:
                # 版本2加JSON审计值，TensorBoard白名单仍只收原loss/weight。
                # 版本1保留既有metrics键集合与逐位数值；缺省即历史版本1。
                metrics['flow_velocity_terminal_revision'] = total.new_tensor(
                    cfg.flow_velocity_terminal_revision, dtype=torch.int64)
            if 'singing_texture' in terminal:
                # 新Flow纹理梯度已包含在上面唯一的组合代理中，这里仅记录。
                texture = terminal['singing_texture']
                scale = cfg.flow_singing_texture * warmup(
                    step, cfg.singing_texture_start_step, cfg.singing_texture_warmup_steps)
                if output.get('flow_singing_endpoint_fraction', 0.) > 0.:
                    scale *= 1. - output['flow_singing_endpoint_fraction']
                metrics.update(flow_singing_texture=texture['loss'],
                               flow_singing_texture_weight=total.new_tensor(scale),
                               flow_singing_envelope=texture['envelope'],
                               flow_singing_contrast=texture['contrast'],
                               flow_singing_modulation=texture['modulation'])
            if 'singing_structure' in terminal:
                # Flow结构项已进入唯一组合VJP；这里全部为detached记账，不能再加梯度。
                structure = terminal['singing_structure']
                scale = cfg.flow_singing_structure * warmup(
                    step, cfg.singing_structure_start_step, cfg.singing_structure_warmup_steps)
                if output.get('flow_singing_endpoint_fraction', 0.) > 0.:
                    scale *= 1. - output['flow_singing_endpoint_fraction']
                metrics.update(flow_singing_structure=structure['loss'],
                               flow_singing_structure_weight=total.new_tensor(scale),
                               flow_singing_structure_temporal=structure['temporal'],
                               flow_singing_structure_crossband=structure['crossband'],
                               flow_singing_structure_midband=structure['midband'])
        if 'flow_singing_endpoint' in output:
            endpoint = output['flow_singing_endpoint']
            # 两项实际权重已在局部VJP中乘过；这里唯一加入一次可导代理。
            # 其余数值仅记账，不能拿detached统计拼出第二次反传。
            total = total + endpoint['endpoint_loss']
            metrics['flow_singing_endpoint'] = endpoint['endpoint_loss'].detach()
            if 'singing_texture' in endpoint:
                texture = endpoint['singing_texture']
                metrics.update(flow_singing_endpoint_texture=texture['loss'],
                               flow_singing_endpoint_texture_weight=total.new_tensor(endpoint['texture_weight']),
                               flow_singing_endpoint_envelope=texture['envelope'],
                               flow_singing_endpoint_contrast=texture['contrast'],
                               flow_singing_endpoint_modulation=texture['modulation'])
            if 'singing_structure' in endpoint:
                structure = endpoint['singing_structure']
                metrics.update(flow_singing_endpoint_structure=structure['loss'],
                               flow_singing_endpoint_structure_weight=total.new_tensor(endpoint['structure_weight']),
                               flow_singing_endpoint_temporal=structure['temporal'],
                               flow_singing_endpoint_crossband=structure['crossband'],
                               flow_singing_endpoint_midband=structure['midband'])
        return total, metrics

    def flow_endpoint_term(self, model, batch, step, *, seed):
        """训练辅助项的唯一权重日程；关闭或尚未开始时不执行任何模型计算。

        两个记录损失均为 detached；只有 endpoint_loss 携带逐块累积的 VJP，
        因而不可再用监控项拼接第二次反传。共同 warmup 留在代理标量外，
        后续训练累积和 GradScaler 缩放仍由标准 backward 负责。
        """
        cfg = self.config.loss
        if (getattr(cfg, 'flow_endpoint_full', 0.) <= 0.
                and getattr(cfg, 'flow_endpoint_low', 0.) <= 0.):
            return None
        if self.config.task != 'acoustic':
            raise ValueError('终点辅助只用于Acoustic')
        scale = warmup(step, cfg.flow_endpoint_start_step, cfg.flow_endpoint_warmup_steps)
        if scale == 0.:
            return None
        from modules.neural.flow_endpoint import flow_endpoint_objective
        result = flow_endpoint_objective(
            model, batch, seed=seed, steps=self.config.model.flow_steps,
            chunk_size=cfg.flow_endpoint_chunk_size,
            full_weight=cfg.flow_endpoint_full, low_weight=cfg.flow_endpoint_low,
            logmel_threshold=cfg.flow_endpoint_low_logmel_threshold)
        loss = scale * result['endpoint_loss']
        return loss, {
            'flow_endpoint_full': result['endpoint_mel'],
            'flow_endpoint_low': result['endpoint_low_energy_mel'],
            'flow_endpoint_low_frames': result['endpoint_low_energy_frames'],
            'flow_endpoint_full_weight': loss.new_tensor(scale * cfg.flow_endpoint_full),
            'flow_endpoint_low_weight': loss.new_tensor(scale * cfg.flow_endpoint_low),
        }

    def waveform_term(self, output, step, *, reference):
        """原完整波形项的唯一公式；执行顺序优化不得复制另一套权重日程。"""
        cfg = self.config.loss
        wave_scale = cfg.waveform * warmup(step, cfg.waveform_start_step, cfg.waveform_warmup_steps)
        waveform = output['waveform_loss']
        part = wave_scale * waveform
        # 沿用旧total相加后的类型提升，连混合dtype下的日志权重也保持原精度。
        dtype = torch.promote_types(reference.dtype, part.dtype)
        return part, {'waveform': waveform,
                      'waveform_weight': reference.new_tensor(wave_scale, dtype=dtype)}
