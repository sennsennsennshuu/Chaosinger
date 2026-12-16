"""完整句 Flow 八步真实终点与短窗冻结声码器 VJP 的正式训练编排。

波形和终点共享按乐句无放回生成的确定性计划，各自按实际选中样本取均值。
只对声码器裁窗，Flow 始终读取所选完整有效乐句；计划与局部噪声由
seed、真实更新 step、rank、已提交微批序号和乐句索引寻址，不增加需要随断点保存的随机游标。
"""
from __future__ import annotations

import math

import torch
from torch.nn import functional as F

from basics.contract import STATE_INDEX, decode_state
from modules.neural.acoustic_waveform import render_acoustic_waveform
from training.physical_objective import ramp
from training.context import loss_frame_mask
from training.waveform_losses import relative_waveform_level, waveform_objectives, weighted_mean
from training.aco_quality import endpoint_detail, paired_texture


def _runs(mask):
    """枚举 CPU bool 时轴上的连续有效区间，右端点不包含在区间内。"""
    values = mask.detach().cpu().tolist() if isinstance(mask, torch.Tensor) else mask
    start = None
    for index, value in enumerate([*values, False]):
        if value and start is None:
            start = index
        elif not value and start is not None:
            yield start, index
            start = None


def _positive_samples(samples, name):
    """bool 虽然继承 int，仍不是合法的训练采样数量；禁止隐式截断浮点数。"""
    if type(samples) is not int or samples < 1:
        raise ValueError(f'{name} 必须为正整数')
    return samples


CONTEXT_FRAMES = 32


class NoWaveformWindowError(ValueError):
    """合法批次缺少训练要求的0.5秒连续窗；区别于时轴或配置输入错误。"""


def audio_visible_mask(batch):
    """训练、预览与采样共用同一音频有效性；谱面 padding 不能升级为真实音频。"""
    frame = batch['frame_mask']
    audio = batch.get('audio_frame_mask', frame)
    if (frame.ndim != 2 or frame.dtype != torch.bool or audio.shape != frame.shape
            or audio.dtype != torch.bool or audio.device != frame.device):
        raise ValueError('音频与谱面 mask 必须为同设备同形 bool[B,T]')
    return loss_frame_mask(batch) & audio


def sampling_seed(config, step, *, rank=0, sample_sequence=0, phrase_index=None):
    """已提交 microbatch 可随严格断点恢复；局部生成器不推进全局随机流。"""
    for name, value in (('step', step), ('rank', rank), ('sample_sequence', sample_sequence)):
        if type(value) is not int or value < 0:
            raise ValueError(f'{name} 必须为非负整数')
    base = config.training.seed + rank + 32452843 * sample_sequence
    return base + (104729 * step if phrase_index is None else 1009 * step + 15485863 * phrase_index)


def window_context(frame_mask_row, start, end):
    """声码器上下文只在所选连续 valid run 内延伸，绝不跨内部孔洞。"""
    for first, last in _runs(frame_mask_row):
        if first <= start < end <= last:
            return max(first, start - CONTEXT_FRAMES), min(last, end + CONTEXT_FRAMES)
    raise ValueError('声码器中心窗跨越无效帧或越界')


def _safe_window_runs(frame_mask, phrase_mask):
    """训练和验证共用有效中心区间。短句只能放宽长度，不能放宽内部上下文。"""
    # 两个布尔轴各取回一次。批量找首尾和所有跳变点，避免把每个补齐帧转成
    # Python 对象再逐个扫描。仍逐句按从左到右顺序生成候选，随机抽样次序不变。
    import numpy as np
    rows = frame_mask.detach().cpu().numpy()
    phrases = rows if phrase_mask is None else phrase_mask.detach().cpu().numpy()
    if not rows.size:
        return
    if np.any(rows & ~phrases):
        raise ValueError('有效音频不能越出原始乐句或覆盖其内部孔洞')
    firsts = phrases.argmax(axis=1)
    lasts = phrases.shape[1] - phrases[:, ::-1].argmax(axis=1)
    padded = np.pad(rows, ((0, 0), (1, 1)))
    edges = padded[:, 1:] != padded[:, :-1]
    for index in range(len(rows)):
        bounds = np.flatnonzero(edges[index]).tolist()
        if not bounds:
            continue
        natural_first, natural_last = int(firsts[index]), int(lasts[index])
        intervals = []
        for first, last in zip(bounds[::2], bounds[1::2]):
            safe_first = first + (CONTEXT_FRAMES if first > natural_first else 0)
            safe_last = last - (CONTEXT_FRAMES if last < natural_last else 0)
            if safe_first < safe_last:
                intervals.append((safe_first, safe_last))
        if intervals:
            yield index, intervals


def choose_windows(frame_mask, config, step, *, samples, rank=0, sample_sequence=0, phrase_mask=None):
    """按不同乐句无放回抽样，内部缺失边界预留 32 帧安全 halo。

    phrase_mask 保留原始乐句范围，区分音频缺失与自然句首句尾/padding。内部
    边界两侧各向有效 run 内缩 32 帧后才判断中心窗长度；自然边缘不额外侵蚀。
    先生成完整候选排列，较小 K 始终是较大 K 的计划前缀。
    """
    _positive_samples(samples, 'samples')
    if frame_mask.ndim != 2 or frame_mask.dtype != torch.bool:
        raise ValueError('coupled 采样要求 [B,T] bool 有效帧掩码')
    if phrase_mask is not None and (phrase_mask.shape != frame_mask.shape or phrase_mask.dtype != torch.bool
            or phrase_mask.device != frame_mask.device):
        raise ValueError('原始乐句 mask 必须与音频有效 mask 同设备同形')
    dt = config.audio['hop_size'] / config.audio['sample_rate']
    minimum = math.ceil(config.training.waveform_min_seconds / dt)
    maximum = math.floor(config.training.waveform_max_seconds / dt)
    if minimum < 1 or maximum < minimum:
        raise ValueError('波形中心窗的帧数上下限无效')
    seed = sampling_seed(config, step, rank=rank, sample_sequence=sample_sequence)
    candidates = []
    for index, runs in _safe_window_runs(frame_mask, phrase_mask):
        intervals = [(first, last) for first, last in runs if last - first >= minimum]
        if intervals:
            candidates.append((index, intervals))
    if not candidates:
        raise NoWaveformWindowError('当前批次没有0.5s连续有效波形窗（内部缺失边界须保留32帧context halo）；不能静默跳过coupled监督')
    generator = torch.Generator().manual_seed(seed)
    order = torch.randperm(len(candidates), generator=generator).tolist()
    windows = []
    for candidate in order[:min(samples, len(candidates))]:
        index, intervals = candidates[candidate]
        interval = int(torch.randint(len(intervals), (1,), generator=generator))
        first, last = intervals[interval]
        length = int(torch.randint(minimum, min(maximum, last - first) + 1, (1,), generator=generator))
        start = int(torch.randint(first, last - length + 1, (1,), generator=generator))
        windows.append((index, start, start + length))
    return windows



def choose_validation_windows(frame_mask, config, step, *, samples, rank=0,
                              sample_sequence=0, phrase_mask=None):
    """验证容许合法短句，仍只读取真实连续有效段；训练的0.5秒硬门槛保持不变。"""
    try:
        return choose_windows(frame_mask, config, step, samples=samples, rank=rank,
            sample_sequence=sample_sequence, phrase_mask=phrase_mask)
    except NoWaveformWindowError:
        # 非法掩码、预算或随机种子等其它 ValueError 不能被当成短句吞掉。
        pass
    candidates = []
    for index, intervals in _safe_window_runs(frame_mask, phrase_mask):
        first, last = max(intervals, key=lambda bounds: bounds[1] - bounds[0])
        candidates.append((index, first, last))
    if not candidates:
        return []
    generator = torch.Generator().manual_seed(
        sampling_seed(config, step, rank=rank, sample_sequence=sample_sequence))
    order = torch.randperm(len(candidates), generator=generator).tolist()
    maximum = math.floor(config.training.waveform_max_seconds
        * config.audio['sample_rate'] / config.audio['hop_size'])
    # 短句使用实际可观测长度，不补零、不拼接孔洞两侧，也不制造最小0.5秒支持。
    return [(candidates[i][0], candidates[i][1],
        min(candidates[i][2], candidates[i][1] + maximum)) for i in order[:samples]]


def choose_window(frame_mask, config, step, *, rank=0, sample_sequence=0, phrase_mask=None):
    """单窗预览复用训练计划；保留原始乐句边界与可恢复微批寻址。"""
    return choose_windows(frame_mask, config, step, samples=1, rank=rank,
        sample_sequence=sample_sequence, phrase_mask=phrase_mask)[0]


def _local_coupled_objectives(model, output, batch, config, vocoder, step, *, rank, sample_sequence,
                              collect_endpoints=False):
    """完整句八步积分一次供两个目标复用，各自使用配置数量的计划前缀。

    两种采样数可以不同，分母分别取实际的 K_wave / K_flow。每句先对
    有效帧求自身均值，再对样本求均值，避免长句或长中心窗改变样本权重。
    """
    if config.loss.waveform_gradient_mode != 'coupled':
        raise ValueError('v3仅允许coupled，禁止波形梯度封锁模式')
    wave_samples = _positive_samples(config.training.waveform_samples, 'waveform_samples')
    flow_samples = _positive_samples(config.training.flow_endpoint_samples, 'flow_endpoint_samples')
    ratio = ramp(step, config.loss.waveform_start_step, config.loss.waveform_warmup_steps)
    endpoint_ratio = ramp(step, config.loss.flow_endpoint_start_step, config.loss.flow_endpoint_warmup_steps)
    wave_enabled = config.loss.waveform > 0 and ratio > 0
    endpoint_enabled = config.loss.flow_endpoint > 0 and endpoint_ratio > 0
    if not wave_enabled and not endpoint_enabled:
        return {}, 0, 0
    count = max(wave_samples if wave_enabled else 0, flow_samples if endpoint_enabled else 0)
    visible_mask = audio_visible_mask(batch)
    selector = choose_validation_windows if collect_endpoints else choose_windows
    plan = selector(visible_mask, config, step, samples=count, rank=rank,
        sample_sequence=sample_sequence, phrase_mask=loss_frame_mask(batch))
    if collect_endpoints:
        # 共享计划可能还包含只参与 Flow 的句子。统计与实际渲染使用同一前缀，
        # 避免关闭波形分支或 K_flow 更大时虚报验证样点和短窗数量。
        wave_plan = plan[:wave_samples] if wave_enabled else []
        output['_validation_waveform_support'] = {
            'selected_phrases': len(wave_plan), 'samples': sum(end-start for _, start, end in wave_plan)
                * config.audio['hop_size'],
            'short_windows': sum((end-start)*config.audio['hop_size']/config.audio['sample_rate']
                < config.training.waveform_min_seconds for _, start, end in wave_plan)}
        if not plan:
            return {}, 0, 0
    # 一次取回所有选中乐句的真实右边界；frame_mask 中的前窗和内部孔洞原样保留。
    indices = [index for index, _, _ in plan]
    selected_mask = batch['frame_mask'][indices]
    positions = torch.arange(1, selected_mask.shape[1] + 1, device=selected_mask.device)
    lengths = (selected_mask.long() * positions).amax(1).detach().cpu().tolist()
    maximum = max(lengths)

    def padded_rows(value):
        # 仅右侧补齐到本组最长句，cat/pad 保留每条原始主干图的反向连接。
        return torch.cat([F.pad(value[index:index + 1, :frames],
            (0, maximum - frames) if value.ndim == 2 else (0, 0, 0, maximum - frames))
            for (index, _, _), frames in zip(plan, lengths)], dim=0)

    coarse = padded_rows(output['coarse_normalized_mel'])
    hidden, code, mask = padded_rows(output['flow_hidden']), padded_rows(output['code']), padded_rows(batch['frame_mask'])
    generators, noises = [], []
    for (index, _, _), frames in zip(plan, lengths):
        generator = torch.Generator(device=coarse.device).manual_seed(
            sampling_seed(config, step, rank=rank, sample_sequence=sample_sequence, phrase_index=index))
        # 必须先以旧 B=1 的原句形状抽样，再补零；直接抽 [K,T_max,M] 会改变
        # 短句的随机数及同一个生成器随后 source_noise 的流位置。
        shape = output['coarse_normalized_mel'][index:index + 1, :frames].shape
        noise = torch.randn(shape, device=coarse.device, dtype=coarse.dtype, generator=generator)
        generators.append(generator)
        noises.append(F.pad(noise, (0, 0, 0, maximum - frames)))
    endpoints = model.flow.endpoint(coarse, hidden, code, mask, torch.cat(noises, dim=0),
        steps=config.model.flow_steps)
    if collect_endpoints:
        # 只在验证保存已算出的整句终点，物理看板不重复执行昂贵的八步 Flow。
        output['_validation_endpoints'] = {index: endpoints[position:position + 1, :frames].detach()
            for position, (index, _, _) in enumerate(plan) for frames in [lengths[position]]}

    endpoint_losses, detail_losses, waveform_losses = [], [], {}
    for position, ((index, start, end), frames, generator) in enumerate(zip(plan, lengths, generators)):
        def row(value):
            # 每句损失仍按原始时轴计算，不把补齐帧计入分母或声码器上下文。
            return value[index:index + 1, :frames]

        supervised = row(visible_mask)
        endpoint = endpoints[position:position + 1, :frames]
        endpoint_mel = endpoint.float() * config.model.mel_std + config.model.mel_mean
        if endpoint_enabled and position < flow_samples:
            target = torch.where(supervised[..., None], row(batch['mel']), endpoint_mel.detach())
            endpoint_losses.append(weighted_mean((endpoint_mel - target).abs(), supervised))
            # 两个数据集使用完全相同的八步边缘目标，验证仍按原口径独立计分。
            if not collect_endpoints and getattr(model, 'training', False):
                # 同一次真实八步生成同时检验边缘方向与局部起伏，避免仅用逐点
                # 误差奖励平滑。验证只保留原计分，训练不再额外运行一次积分。
                detail = endpoint_detail(endpoint_mel, target, supervised)
                texture = paired_texture(endpoint_mel, target, supervised, endpoint=True)
                detail_losses.append(detail + texture)
        if not wave_enabled or position >= wave_samples:
            continue
        # 声码器额外读取左右 32 帧上下文，只有中心的连续有效窗参与波形监督。
        first, last = window_context(visible_mask[index], start, end)
        mel = endpoint_mel[:, first:last]
        # 保留整句原始 F0，包括末端音频缺失后的谱面条件，避免最后一帧扫频被截断。
        full_f0 = output['f0'][index:index + 1].float()
        f0 = full_f0[:, first:last]
        visible = supervised[:, first:last]
        voiced = row(output['voiced'])[:, first:last] & visible
        parameters = row(output['source_filter'])[:, first:last].float()
        source_noise = torch.randn((1, 1, (last - first) * vocoder.generator.upp),
            device=mel.device, dtype=torch.float32, generator=generator)
        # 关闭 autocast 仅保证 FP32；不能使用 no_grad 或 detach 封锁 VJP。
        with torch.autocast(device_type=mel.device.type, enabled=False):
            audio = render_acoustic_waveform(vocoder, model.wave_source, parameters,
                mel.float(), f0, voiced, visible, source_noise,
                phase=vocoder.generator.source_phase(full_f0)[:, :,
                    first * vocoder.generator.upp:last * vocoder.generator.upp])
            hop = config.audio['hop_size']
            audio = audio[:, (start - first) * hop:(end - first) * hop]
            target = batch['waveform'][index:index + 1, start * hop:end * hop].float()
            # 紧凑单卡 ACO 可复用固定短窗图；验证、普通训练和未安装图的实例仍用原函数。
            objective = (waveform_objectives if collect_endpoints else
                         getattr(vocoder, '_aco_waveform_objectives', waveform_objectives))
            losses = objective(audio, target,
                batch['f0'][index:index + 1, start:end], batch['voiced'][index:index + 1, start:end],
                visible_mask[index:index + 1, start:end],
                sample_rate=config.audio['sample_rate'], hop=hop)
            if not collect_endpoints and getattr(model, 'training', False):
                # 与八步终点共用同一条音频和有效中心窗；保留历史验证指标定义。
                losses['wave_level'] = relative_waveform_level(
                    audio, target, visible_mask[index:index + 1, start:end],
                    sample_rate=config.audio['sample_rate'], hop=hop)
            # 接触商只使用当前句且有真实音频支持的逐轴权重，内部孔洞不补监督。
            physical = decode_state(batch['state_target'][index:index + 1, first:last])
            cq = physical['egg_contact_quotient']
            cq_weight = batch['state_weight'][index:index + 1, first:last,
                STATE_INDEX['egg_contact_quotient']] * visible
            losses['micro_contact'] = weighted_mean((parameters[..., 0].sigmoid() - cq).abs(), cq_weight)
        for name, value in losses.items():
            waveform_losses.setdefault(name, []).append(value)
    terms = {}
    if endpoint_losses:
        terms['flow_endpoint'] = torch.stack(endpoint_losses).mean() * config.loss.flow_endpoint * endpoint_ratio
        if detail_losses:
            # 与原八步终点共用选句和渐入系数，附加项只取其权重的五分之一。
            terms['flow_detail'] = torch.stack(detail_losses).mean() * (.2 * config.loss.flow_endpoint * endpoint_ratio)
    scales = {'wave_level': .55, 'wave_stft': config.loss.waveform_stft, 'wave_valley': config.loss.inter_harmonic_valley,
        'wave_macro': config.loss.waveform_macro, 'wave_macro_delta': config.loss.waveform_macro_difference,
        'wave_hf_mod': config.loss.glottal_modulation,
        'lf_cycle_coherence': config.loss.lf_cycle_coherence, 'glottal_tilt': config.loss.glottal_tilt}
    for name, values in waveform_losses.items():
        scale = config.loss.glottal if name == 'micro_contact' else scales[name] * config.loss.waveform
        terms[name] = torch.stack(values).mean() * scale * ratio
    return terms, min(wave_samples, len(plan)) if wave_enabled else 0, len(endpoint_losses)


def coupled_waveform_objectives(model, output, batch, config, vocoder, step, *, rank=0,
                                sample_sequence=0, distributed=False, collect_endpoints=False):
    """训练时按全球实际句数归一；rank0-only 验证必须显式保持 distributed=False。

    DDP 随后会对梯度除 world_size，因此本地均值乘 world_size*K_local/K_global。
    波形/终点分别计数。先完整计算本地目标再汇总计数与失败位，某 rank 无安全窗
    或渲染失败时所有 rank 同步退出，不能让其余 rank 卡在归一 collective。
    """
    error = None
    terms, wave_count, flow_count = {}, 0, 0
    try:
        terms, wave_count, flow_count = _local_coupled_objectives(model, output, batch,
            config, vocoder, step, rank=rank, sample_sequence=sample_sequence,
            **({'collect_endpoints': True} if collect_endpoints else {}))
    except Exception as caught:
        error = caught
    if distributed:
        if not torch.distributed.is_initialized():
            raise RuntimeError('分布式 coupled 归一要求已初始化 process group')
        counts = torch.tensor([wave_count, flow_count, int(error is not None)],
            device=output['mel'].device, dtype=torch.int64)
        torch.distributed.all_reduce(counts)
        global_wave, global_flow, failures = counts.tolist()
        if failures:
            messages = [None] * torch.distributed.get_world_size()
            torch.distributed.all_gather_object(messages, None if error is None else str(error))
            raise ValueError(f'coupled 本地目标分布式失败：{messages}') from error
        world = torch.distributed.get_world_size()
        terms = {name: value * (world * (flow_count if name in ('flow_endpoint', 'flow_detail') else wave_count)
            / max(1, global_flow if name in ('flow_endpoint', 'flow_detail') else global_wave))
            for name, value in terms.items()}
    elif error is not None:
        raise error
    # 空切片求和保留到 Mel 的零梯度连接，避免整句 FP16 求和溢出、
    # 无效填充含 NaN 时再乘零污染所有分支（包括尚未渐入的空目标）。
    zero = output['mel'].unsqueeze(0)[:0].sum()
    return {'total': sum(terms.values(), zero), **terms}
