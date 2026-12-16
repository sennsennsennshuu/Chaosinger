"""单卡 ACO 全集验证。入口只接收 Trainer，训练循环和 DDP 仍由 runner 负责。

读入顺序决定 Flow 监督随机流，长度排序仅改变前向的装箱。每个读入组内再
按带上下文的真实长度合并声码器调用。CPU 只接收还原原长后的单句数据，
复用训练损失和 H 物理统计，最后按原索引收集，任一失败均不提交新报告。
"""
from __future__ import annotations

from collections import defaultdict, deque
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
import math
import multiprocessing
import os
import time

import torch
from torch.nn.utils.rnn import pad_sequence

from basics.contract import STATE_INDEX, decode_state
from modules.neural.acoustic_waveform import render_acoustic_waveform
from training import waveform_training as wt
from training.context import loss_frame_mask
from training.physical_metrics import (_batch_integer, _complete_hops, _metric_frame_mask,
    _observation_mask, aggregate_physical_metrics, aggregate_state_physical_metrics,
    metric_scalars, state_physical_metrics, waveform_physical_metrics)
from training.physical_objective import ramp, supervised_objectives
from training.v3_data import collate_v3
from training.waveform_losses import waveform_objectives, weighted_mean
from utils.checkpoint import atomic_json, cpu_tree


@dataclass(frozen=True)
class _Schedule:
    """沿用 coupled 的两个独立渐入时钟。关闭和无可用窗的统计含义不同。"""
    wave: float
    endpoint: float
    samples: int

    @classmethod
    def at(cls, config, step):
        loss, train = config.loss, config.training
        if loss.waveform_gradient_mode != 'coupled':
            raise ValueError('v3 仅允许 coupled 波形目标')
        nw = wt._positive_samples(train.waveform_samples, 'waveform_samples')
        nf = wt._positive_samples(train.flow_endpoint_samples, 'flow_endpoint_samples')
        wave = ramp(step, loss.waveform_start_step, loss.waveform_warmup_steps) if loss.waveform > 0 else 0.
        endpoint = (ramp(step, loss.flow_endpoint_start_step, loss.flow_endpoint_warmup_steps)
                    if loss.flow_endpoint > 0 else 0.)
        return cls(wave, endpoint, max(nw if wave else 0, nf if endpoint else 0))


@dataclass(frozen=True)
class _Window:
    """[start,end) 计分，[a,b) 才是声码器输入。后者不能跨过音频缺口。"""
    start: int
    end: int
    a: int
    b: int


@dataclass
class _Phrase:
    index: int
    item: dict
    frames: int
    runs: list
    window: _Window | None

    @property
    def length(self):
        # 训练 Flow 使用原始时轴；终点只裁最后一个真实谱面帧之后的 padding。
        return self.item['frame_mask'].shape[0]


def _single(item):
    """在 CPU 给原句添加批轴，保留各字段独立长度及音频不足一 hop 的余数。"""
    return {k: [v] if k == 'uid' else v.unsqueeze(0) for k, v in item.items()}


def _read_group(dataset, indices, config, step, sequence, schedule):
    """由单个读取线程顺序访问原 reader，保持验证和训练共享的冻结缓存检查。"""
    rows = []
    for index in indices:
        item = dataset[index]
        batch = _single(item)
        for key in ('sample_rate', 'hop_size'):
            if _batch_integer(batch, key, config.audio[key]) != config.audio[key]:
                raise ValueError(f'H 缓存 {key} 与验证音频网格不同')
        mask = _metric_frame_mask(batch)
        _complete_hops(batch['waveform'], mask, config.audio['hop_size'])
        if batch['f0'].shape != mask.shape:
            raise ValueError('f0 必须与 frame_mask 同形，禁止广播')
        visible = wt.audio_visible_mask(batch)
        positions = item['frame_mask'].nonzero()
        if not positions.numel():
            raise ValueError(f'验证样本 {index} 的谱面为空')
        # 原路径每次只传一条乐句。批量抽 K 条会改变候选顺序、随机窗长、
        # 短句回退和不同句子的权重，因此计划始终在独立的 B=1 时轴上产生。
        window = None
        if schedule.samples:
            plan = wt.choose_validation_windows(visible, config, step, samples=schedule.samples,
                sample_sequence=sequence, phrase_mask=loss_frame_mask(batch))
            if plan:
                _, start, end = plan[0]
                window = _Window(start, end, *wt.window_context(visible[0], start, end))
        rows.append(_Phrase(index, item, int(positions[-1, 0]) + 1, list(wt._runs(visible[0])), window))
    return rows


def _buckets(rows, frames, count):
    """先按字段集区分可选观测，再按长度装箱。超预算的单句仍须完整执行。"""
    fields = defaultdict(list)
    for row in rows:
        fields[frozenset(row.item)].append(row)
    for group in fields.values():
        bucket = []
        for row in sorted(group, key=lambda r: r.length):
            if bucket and (len(bucket) >= count or (len(bucket) + 1) * row.length > frames):
                yield bucket
                bucket = []
            bucket.append(row)
        if bucket:
            yield bucket


def _flow_draws(rows, device):
    """复制 ResidualFlow.training_loss 的全局抽样次序，不以 step 重置训练 RNG。

    原版 eval 的教师和声学主干不抽随机数，故可以在分桶前按原索引逐句抽好
    正态噪声和时间分数。CUDA 对形状敏感，不能先抽整个补齐批次再按句切分。
    """
    draws = {}
    for row in rows:
        noise = torch.randn((1, *row.item['mel'].shape), dtype=torch.float32, device=device)
        fraction = torch.rand((1,), device=device)
        draws[row.index] = (noise[0], fraction)
    return draws


def _flow_loss(flow, output, batch, config, rows, draws):
    """复用原速度场，一次前向获得各句独立的流匹配均方误差。

    training_loss 的标量出口会把整批按总帧数归一，且内部不能传入原序噪声。
    这里只有抽样搬到分桶前，初态、只读帧目标、时间和有效分母与原实现相同。
    """
    score = batch['frame_mask']
    visible = wt.audio_visible_mask(batch)
    coarse = output['coarse_normalized_mel']
    hidden = output['flow_hidden']
    target = torch.where(visible[..., None], batch['mel'], 0.)
    target = (target.float() - config.model.mel_mean) / config.model.mel_std
    if target.shape != coarse.shape or target.shape[:2] != score.shape:
        raise ValueError('Flow 目标、粗 Mel 与完整时轴形状不同')
    if not torch.isfinite(target).all():
        raise ValueError('Flow 有效监督 Mel 不能含 NaN/Inf')
    target = torch.where(visible[..., None], target, coarse.detach().float())
    noise, fraction = zip(*(draws.pop(row.index) for row in rows))
    start = torch.lerp(pad_sequence(noise, batch_first=True), coarse.detach().float(), flow.t0)
    fraction = torch.cat(fraction)
    time = flow.t0 + (1. - flow.t0) * fraction
    path = torch.lerp(start, target, fraction[:, None, None])
    expected = (target - start) / (1. - flow.t0)
    prediction = flow.velocity(path.to(hidden.dtype), time, hidden, coarse.detach(), output['code'], score)
    difference = torch.where(visible[..., None], prediction.float() - expected, 0.)
    return difference.square().sum((1, 2)) / (visible.sum(1).clamp_min(1) * target.shape[-1])


def _endpoints(owner, rows, output, batch, schedule):
    """整句 Heun 积分一次，coupled 和物理看板共享同一结果。

    原验证每次调用 coupled 的句内索引均为 0，不能改用桶内行号或数据集下标。
    短窗激励沿用该句抽完 Mel 后的生成器。物理激励另用带偏移的独立随机流，
    即使渐入尚未开始、短窗为空或本次复用了终点，也不会移动整句激励。
    """
    config = owner.config
    coarse = output['coarse_normalized_mel']
    upp = owner.vocoder.generator.upp
    seed = wt.sampling_seed(config, owner.global_step, sample_sequence=owner.microbatch, phrase_index=0)
    physical_seed = (wt.sampling_seed(config, owner.global_step, sample_sequence=owner.microbatch)
                     + 32452843) % (2**63 - 1)
    noises, sources = [], []
    for row in rows:
        gen = torch.Generator(device=coarse.device).manual_seed(seed)
        noise = torch.randn((1, row.frames, coarse.shape[-1]), dtype=coarse.dtype,
                            device=coarse.device, generator=gen)
        noises.append(noise[0])
        center = full = None
        if schedule.wave and row.window:
            center = torch.randn((1, 1, (row.window.b - row.window.a) * upp), dtype=torch.float32,
                                 device=coarse.device, generator=gen)
        if row.runs:
            generator = torch.Generator(device=coarse.device).manual_seed(physical_seed)
            full = torch.randn((1, 1, row.frames * upp), dtype=torch.float32,
                               device=coarse.device, generator=generator)
        sources.append((center, full))
    maximum = max(row.frames for row in rows)
    endpoint = owner.model.flow.endpoint(coarse[:, :maximum], output['flow_hidden'][:, :maximum],
        output['code'][:, :maximum], batch['frame_mask'][:, :maximum],
        pad_sequence(noises, batch_first=True), steps=config.model.flow_steps)
    return endpoint.float() * config.model.mel_std + config.model.mel_mean, sources


def _phases(generator, rows, output, batch):
    """把最后一帧延长到桶尾，只为保持每句末端线性扫频的下一帧仍是它自身。

    H 渲染先按最后一个真实谱面帧裁尾，保留音频缺口中可用的谱面 F0。
    coupled 相位来自包含原生 padding 的整条输入。只有确实存在原生尾部
    padding 时两者才需要不同的相位，普通句不重复积分。
    """
    f0, voiced, score = output['f0'], output['voiced'], batch['frame_mask']
    if (not f0.is_floating_point() or voiced.dtype != torch.bool or f0.shape != score.shape
            or voiced.shape != score.shape or f0.device != score.device or voiced.device != score.device):
        raise ValueError('H 渲染需要与 frame_mask 同形同设备的浮点 f0 和 bool voiced')
    f0 = f0.float()
    finite = torch.isfinite(f0)
    if (wt.audio_visible_mask(batch) & voiced & ~finite).any():
        raise FloatingPointError('H 渲染有效有声帧的预测 F0 含 NaN/Inf')
    safe = torch.where(score & voiced & finite, f0, 0.)
    positions = torch.arange(score.shape[1], device=score.device)[None]

    def phase(value, lengths):
        last = torch.tensor(lengths, device=score.device)[:, None] - 1
        return generator.source_phase(value.gather(1, torch.minimum(positions, last)))

    physical = phase(safe, [r.frames for r in rows])
    # 正式 AcousticSinger 已将清音、谱面孔洞和补齐的 f0 置零。整句与原始
    # 轨迹不同时仍按原 coupled 原样积分，不能在计分窗起点重置相位。
    same = all(r.length == r.frames for r in rows) and torch.equal(safe, f0)
    coupled = physical if same else phase(f0, [r.length for r in rows])
    return safe, physical, coupled


class _Renderer:
    """跨声学小批收集真实等长块。不能将短块右补零后一起卷积再裁回。

    PC-NSF 每层都有自身的边界和偏置，补零后再裁会改变原本已有效的尾部。
    先按带 32 帧上下文的实际长度分类，渲染后只取中心填回对应句的原位置。
    """
    def __init__(self, owner, rows, render_frames):
        self.owner = owner
        self.hop = owner.config.audio['hop_size']
        self.upp = owner.vocoder.generator.upp
        if (type(self.upp) is not int or self.upp < 1
                or getattr(owner.model.wave_source, 'hop', self.hop) != self.hop):
            raise ValueError('H 验证声码器采样网格不一致')
        seconds = owner.config.training.waveform_max_seconds
        self.chunk = max(1, round(seconds * owner.config.audio['sample_rate'] / self.hop))
        self.render_frames = render_frames
        self.blocks = defaultdict(list)
        # 一次整组回传，避免每个声码器块单独同步 GPU。未渲染的上下文和孔洞保持零。
        self.audio = torch.zeros(sum(r.length for r in rows) * self.hop,
                                 device=owner.validation_device, dtype=torch.float32)
        self.waves = dict(zip((r.index for r in rows),
                              self.audio.split([r.length * self.hop for r in rows])))
        self.centers = {}

    def add(self, rows, output, batch, mel, sources):
        safe, physical, coupled = _phases(self.owner.vocoder.generator, rows, output, batch)
        hop, upp = self.hop, self.upp
        for i, row in enumerate(rows):
            center, full = sources[i]
            if center is not None:
                w = row.window
                self.centers[row.index] = center.new_empty((w.end - w.start) * hop)
                self._piece(i, output, mel, output['f0'], coupled, center, w, self.centers[row.index])
            for first, last in row.runs:
                for start in range(first, last, self.chunk):
                    end = min(start + self.chunk, last)
                    # 已知连续段边界，直接按 window_context 的同一范围裁取，避免
                    # 重新扫描整句或反复将掩码从 GPU 拉回 CPU。
                    a = max(first, start - wt.CONTEXT_FRAMES)
                    b = min(last, end + wt.CONTEXT_FRAMES)
                    self._piece(i, output, mel, safe, physical, full[:, :, a * upp:b * upp],
                                _Window(start, end, a, b), self.waves[row.index][start * hop:end * hop])

    def _piece(self, i, output, mel, pitch, phase, noise, window, dest):
        a, b = window.a, window.b
        # [a,b) 完全位于同一个有效 run，故 mask 每一帧都为真。保留原预测
        # voiced，绝不能以训练标签替换合成端清浊。此处只留视图，装箱时再拼。
        args = (output['source_filter'][i:i+1, a:b], mel[i:i+1, a:b],
                pitch[i:i+1, a:b], output['voiced'][i:i+1, a:b], noise,
                phase[i:i+1, :, a * self.upp:b * self.upp])
        self.blocks[b - a].append((args, (window.start - a) * self.hop, dest))

    def render(self):
        """声码器始终使用 FP32，显式相位切片保持 FP64；分块上限只限制显存。"""
        for length, blocks in self.blocks.items():
            limit = max(1, self.render_frames // length)
            for pos in range(0, len(blocks), limit):
                group = blocks[pos:pos + limit]
                columns = zip(*(args for args, _, _ in group))
                params, mel, pitch, voiced, noise, phase = (torch.cat(parts) for parts in columns)
                with torch.autocast(device_type=mel.device.type, enabled=False):
                    waves = render_acoustic_waveform(self.owner.vocoder, self.owner.model.wave_source,
                        params.float(), mel.float(), pitch.float(), voiced, torch.ones_like(voiced),
                        noise, phase=phase)
                if waves.shape != (len(group), length * self.hop):
                    raise ValueError('声码器输出的块数或采样长度不符')
                for audio, (_, offset, dest) in zip(waves, group):
                    dest.copy_(audio[offset:offset + dest.numel()])
            blocks.clear()
        windows = {}
        if self.centers:
            joined = torch.cat(list(self.centers.values())).cpu()
            windows = dict(zip(self.centers, joined.split([v.numel() for v in self.centers.values()])))
        full = self.audio.cpu().split([v.numel() for v in self.waves.values()])
        return dict(zip(self.waves, full)), windows


def _coupled(config, schedule, row, pred, batch, center):
    """逐句复用原波形目标和接触商归一。无安全窗时不创建任何虚构损失项。

    端点损失只取有窗的句子，再按整句真实音频帧求均值；接触商则包含短窗
    的实际上下文。各自的权重、渐入和分母不能由同批其它句子的长度决定。
    """
    if not schedule.samples:
        return {}, None
    loss = config.loss
    hop, rate = config.audio['hop_size'], config.audio['sample_rate']
    window = row.window
    samples = (window.end - window.start) * hop if window and schedule.wave else 0
    support = {'selected_phrases': int(samples > 0), 'samples': samples,
               'short_windows': int(0 < samples / rate < config.training.waveform_min_seconds)}
    terms = {}
    if window is None:
        return terms, support
    visible = wt.audio_visible_mask(batch)
    if schedule.endpoint:
        endpoint = pred['endpoint']
        mask = visible[:, :row.frames]
        target = torch.where(mask[..., None], batch['mel'][:, :row.frames], endpoint)
        terms['flow_endpoint'] = (weighted_mean((endpoint - target).abs(), mask)
                                  * loss.flow_endpoint * schedule.endpoint)
    if schedule.wave:
        start, end, a, b = window.start, window.end, window.a, window.b
        values = waveform_objectives(center[None], batch['waveform'][:, start * hop:end * hop].float(),
            batch['f0'][:, start:end], batch['voiced'][:, start:end], visible[:, start:end],
            sample_rate=rate, hop=hop)
        cq = decode_state(batch['state_target'][:, a:b])['egg_contact_quotient']
        weight = batch['state_weight'][:, a:b, STATE_INDEX['egg_contact_quotient']] * visible[:, a:b]
        values['micro_contact'] = weighted_mean((pred['contact'].float().sigmoid() - cq).abs(), weight)
        scales = {'wave_stft': loss.waveform_stft, 'wave_valley': loss.inter_harmonic_valley,
                  'wave_macro': loss.waveform_macro, 'wave_macro_delta': loss.waveform_macro_difference,
                  'wave_hf_mod': loss.glottal_modulation, 'lf_cycle_coherence': loss.lf_cycle_coherence,
                  'glottal_tilt': loss.glottal_tilt}
        for key, value in values.items():
            scale = loss.glottal if key == 'micro_contact' else scales[key] * loss.waveform
            terms[key] = value * scale * schedule.wave
    return terms, support


def _physical(config, batch, pred, wave, support):
    """与 validation_physical_metrics 共用整句 FP64 测量和 GT 分位统计。

    入口已经核验每句原始网格与尾数。清浊缺测会移除 RMS 支持，单独的 F0
    缺测仅排除 GT 谐波分析；预测端保留各自的 F0 和清浊，绝不借用 GT。
    """
    mask = _metric_frame_mask(batch)
    hop = config.audio['hop_size']
    target = _complete_hops(batch['waveform'], mask, hop)
    pitch = batch['f0']
    if 'f0_mask' in batch:
        pitch = pitch.masked_fill(~_observation_mask(batch, 'f0_mask'), 0.)
    waveform = waveform_physical_metrics(wave[None], target, pitch, batch['voiced'], mask,
        sample_rate=config.audio['sample_rate'], hop=hop,
        predicted_f0=pred['f0'], predicted_voiced=pred['voiced'])
    state = state_physical_metrics(pred, {**batch, 'waveform': target, 'hop_size': hop})
    return {'waveform': waveform, 'state': state, 'waveform_loss_support': support}


@torch.no_grad()
def _score(config, step, schedule, row, pred, wave, center):
    """逐句 CPU 工作单元。返回纯标量和 JSON 字典，绝不向工作进程传递模型。"""
    batch = _single(row.item)
    terms = supervised_objectives(pred, batch, config, step)
    coupled, support = _coupled(config, schedule, row, pred, batch, center)
    terms['total'] = terms['total'] + sum(coupled.values(), pred['mel'].unsqueeze(0)[:0].sum())
    terms.update(coupled)
    losses = {name: float(value) for name, value in terms.items()}
    for name, value in losses.items():
        if not math.isfinite(value):
            raise FloatingPointError(f'验证样本 {row.index} 目标非有限：{name}')
    return row.index, losses, _physical(config, batch, pred, wave, support)


def _save_previews(owner, rows, output, previews):
    """预览句也参与批量前向。只留需要的原长切片，避免保留整桶隐藏层。"""
    train = owner.config.training
    if (owner.monitor is None or not train.val_with_vocoder
            or owner.global_step % train.tensorboard_media_interval):
        return
    for i, row in enumerate(rows):
        if row.index >= train.num_valid_plots:
            continue
        names = ('mel', 'coarse_mel', 'coarse_normalized_mel', 'flow_hidden', 'code',
                 'f0', 'voiced', 'source_filter')
        previews[row.index] = (row, {k: output[k][i:i+1, :row.length].clone() for k in names})


def _preview(owner, previews):
    """按原编号调用 runner 的预览。无安全窗时不补位，保留原有独立八步和媒体归一。"""
    from training.runner import _to

    with owner.autocast(owner.validation_device):
        for index in sorted(previews):
            row, one = previews[index]
            sample = _to(_single(row.item), owner.validation_device)
            owner._preview(owner.model, owner.vocoder, one, sample, index)
    previews.clear()


def _predict(owner, rows, draws, schedule, renderer, previews):
    """教师沿用 condition(validation=True) 的原精度，只有 ACO 和 Flow 进入 autocast。"""
    from training.runner import _to

    # 原录音保留在 CPU，避免向显卡传整句波形再被教师 index_select 一遍。
    # 预测需要的其他输入仍走原 collate 和条件选择，不回填真实录音状态。
    device = owner.validation_device
    batch = collate_v3([{k: v for k, v in row.item.items() if k != 'waveform'} for row in rows])
    batch = owner.condition(_to(batch, device), validation=True)
    with owner.autocast(device):
        output = owner.model(batch)
        flow = _flow_loss(owner.model.flow, output, batch, owner.config, rows, draws)
        endpoint, sources = _endpoints(owner, rows, output, batch, schedule)
        _save_previews(owner, rows, output, previews)
    renderer.add(rows, output, batch, endpoint, sources)
    # 拷回损失/物理统计真正使用的字段；不能把 flow_hidden 等大张量留到 CPU 队列。
    host = {k: output[k].cpu() for k in ('mel', 'macro_env', 'f0', 'voiced', 'code') if k in output}
    if 'state' in output and output['state'] is not output.get('code'):
        host['state'] = output['state'].cpu()
    flow = flow.cpu()
    if schedule.endpoint:
        endpoint = endpoint.cpu()
    if schedule.wave:
        contacts = output['source_filter'][..., 0].float().contiguous().cpu()
    for i, row in enumerate(rows):
        pred = {k: v[i:i+1, :row.length] for k, v in host.items()}
        pred['flow_loss'] = flow[i]
        if row.window and schedule.endpoint:
            pred['endpoint'] = endpoint[i:i+1, :row.frames]
        if row.window and schedule.wave:
            pred['contact'] = contacts[i:i+1, row.window.a:row.window.b]
        yield row.index, pred


def _groups(owner, frame_limit):
    """只在有限的读入组内重排。既能按原序消费全局 RNG，又可合并不同桶的尾块。"""
    dataset, train = owner.valid, owner.config.training
    lengths = getattr(dataset, 'lengths', None)
    group, frames = [], 0
    for index in range(len(dataset)):
        length = lengths[index] if lengths is not None else 1
        if group and (frames + length > frame_limit or len(group) >= 192):
            yield group
            group, frames = [], 0
        group.append(index)
        frames += length
    if group:
        yield group


def _limits(owner):
    """只限制同批驻留量。给八步前向、声码器特征图和 CUDA 工作区分别留余量。"""
    train = owner.config.training
    if owner.validation_device.type == 'cuda':
        device = owner.validation_device
        # 训练后 allocator 仍可能持有大量可复用的空闲块，不能只看设备空闲值。
        available = (torch.cuda.mem_get_info(device)[0] + torch.cuda.memory_reserved(device)
                     - torch.cuda.memory_allocated(device))
        gib = max(1, available // 2**30)
    else:
        gib = 1
    return (min(train.max_batch_frames, 24576, 3072 * gib), min(train.max_batch_size, 32),
            min(98304, 16384 * gib), min(2048, 256 * gib))


def _cpu_init():
    # 每句的 FFT 和小张量运算单线程完成，避免多个工作进程再各自开满 CPU。
    torch.set_num_threads(1)


def _process_score(config, step, schedule, row, pred, wave, center):
    """只反序列化单句数组。进程间传张量视图会把整个桶放进共享内存。"""
    row.item = {k: torch.from_numpy(v) if k != 'uid' else v for k, v in row.item.items()}
    pred = {k: torch.from_numpy(v) for k, v in pred.items()}
    return _score(config, step, schedule, row, pred, torch.from_numpy(wave),
                  None if center is None else torch.from_numpy(center))


def _submit(pool, config, step, schedule, row, pred, wave, center):
    if isinstance(pool, ThreadPoolExecutor):
        return pool.submit(_score, config, step, schedule, row, pred, wave, center)
    # spawn 不继承 CUDA 上下文。只序列化 CPU 目标和预测；不要为每句数十个视图
    # 创建共享文件或句柄，也不要携带整块波形的底层 storage。
    names = ('uid', 'state_target', 'state_weight', 'state_mask', 'frame_mask', 'loss_frame_mask',
             'audio_frame_mask', 'voiced_mask', 'voiced', 'f0', 'f0_mask', 'mel', 'waveform',
             'macro_env', 'macro_mask', 'macro_weight')
    item = {k: v.numpy() if k != 'uid' else v for k, v in row.item.items() if k in names}
    payload = _Phrase(row.index, item, row.frames, [], row.window)
    arrays = {k: v.numpy() for k, v in pred.items()}
    return pool.submit(_process_score, config, step, schedule, payload, arrays,
                       wave.numpy(), None if center is None else center.numpy())


def _pool(owner):
    """小批走线程以免冷启动开销。全集使用有界 spawn 进程并行执行原 FP64 统计。"""
    train = owner.config.training
    cpus = getattr(os, 'process_cpu_count', os.cpu_count)() or 1
    workers = min(12, max(1, cpus - 1), max(train.validation_cpu_threads, train.num_workers * 3))
    if len(owner.valid) < 32 or not train.num_workers or workers == 1:
        return ThreadPoolExecutor(max_workers=min(workers, 2), thread_name_prefix='aco-score')
    if os.name == 'nt':
        # Windows 的每个 spawn 都需加载 Torch 动态库，限制额外的提交内存。
        workers = min(workers, 3)
    return ProcessPoolExecutor(max_workers=workers, initializer=_cpu_init,
                               mp_context=multiprocessing.get_context('spawn'))


@contextmanager
def _scorers(owner):
    """出错立即取消未开始的队列，等已运行的统计结束后才能恢复线程和模型状态。"""
    pool = _pool(owner)
    try:
        yield pool
    finally:
        pool.shutdown(wait=True, cancel_futures=True)


def _collect(records, pending):
    """按原序提交并按原序取回，任一子任务异常都阻止发布不完整的验证结果。"""
    for expected, task in pending.popleft():
        index, losses, physics = task.result()
        if index != expected or records[index] is not None:
            raise ValueError(f'验证索引错位或重复：{index}')
        records[index] = (losses, physics)


def _evaluate(owner):
    """单线程预取下一组，GPU 计算本组，CPU 并行统计上一组；最多保留两组待收结果。"""
    config = owner.config
    schedule = _Schedule.at(config, owner.global_step)
    frames, count, group_frames, render_frames = _limits(owner)
    records = [None] * len(owner.valid)
    pending = deque()
    groups = iter(_groups(owner, group_frames))
    started = time.monotonic()
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix='aco-read') as reader, _scorers(owner) as pool:
        def read_next():
            ids = next(groups, None)
            if ids is not None:
                return reader.submit(_read_group, owner.valid, ids, config,
                                     owner.global_step, owner.microbatch, schedule)

        future = read_next()
        while future is not None:
            rows = future.result()
            future = read_next()
            renderer = _Renderer(owner, rows, render_frames)
            draws = _flow_draws(rows, owner.validation_device)
            predicted, previews = {}, {}
            for bucket in _buckets(rows, frames, count):
                predicted.update(_predict(owner, bucket, draws, schedule, renderer, previews))
            if previews:
                _preview(owner, previews)
            full, centers = renderer.render()
            del renderer
            pending.append([(row.index, _submit(pool, config, owner.global_step, schedule, row,
                predicted[row.index], full[row.index], centers.get(row.index))) for row in rows])
            if len(pending) >= 2:
                _collect(records, pending)
            if len(records) >= 256:
                print('ACO 验证进度', owner.global_step, rows[-1].index + 1, '/', len(records),
                      '已完成渲染，耗时秒', round(time.monotonic() - started, 2), flush=True)
        while pending:
            _collect(records, pending)
    if not records or any(value is None for value in records):
        raise ValueError('ACO 全验证集为空或缺失样本')
    return records


def _commit(owner, records):
    """逐句等权。某句没有安全窗时缺项按零贡献处理，分母仍为全验证集句数。"""
    sums, physics = {}, []
    for losses, physical in records:
        for name, value in losses.items():
            sums[name] = sums.get(name, 0.) + value
        physics.append(physical)
    means = {name: value / len(records) for name, value in sums.items()}
    physical = {
        'waveform': aggregate_physical_metrics([entry['waveform'] for entry in physics]),
        'state': aggregate_state_physical_metrics([entry['state'] for entry in physics]),
        'prediction_waveform_available': True, 'validation_acoustic': None,
        'scope': 'whole_target_phrase_gt_rms_quartiles; masked_context_and_audio_gaps_excluded'}
    if owner.monitor:
        owner.monitor.scalars('valid', means, owner.global_step)
        scalars = {kind + '/' + key: value for kind in ('waveform', 'state')
                   for key, value in metric_scalars(physical[kind]).items()}
        owner.monitor.physical_scalars(scalars, owner.global_step)
    result = {'schema_version': 3, 'step': owner.global_step, 'samples': len(records),
              'losses': means, 'physical_metrics': physical, 'physical_samples': physics,
              'weights': 'ema', 'device': str(owner.validation_device)}
    atomic_json(owner.output / 'validation_latest.json', result)
    return result


@torch.no_grad()
def validate_aco(owner):
    """同卡单进程 ACO 验证入口。由 Trainer.validate 在通用验证流程之前分派。

    与 runner 共享随机状态协议，保留原 model 对象和参数引用。即使 EMA 载入、
    读取、媒体、CPU 统计或原子写入中途失败，也必须恢复训练参数和随机游标。
    """
    from training.runner import _capture_rng, _restore_rng

    if (owner.config.task != 'acoustic' or owner.distributed or owner.rank != 0
            or owner.device != owner.validation_device):
        raise ValueError('ACO 快速验证只支持单进程、同设备的声学任务')
    rng = _capture_rng(owner.device)
    old_threads = torch.get_num_threads()
    was_training = owner.model.training
    raw = cpu_tree(owner.model.state_dict())
    try:
        owner.model.load_state_dict(owner.ema, strict=True)
        owner.model.eval()
        torch.set_num_threads(1)
        return _commit(owner, _evaluate(owner))
    finally:
        try:
            owner.model.load_state_dict(raw, strict=True)
        finally:
            owner.model.train(was_training)
            torch.set_num_threads(old_threads)
            _restore_rng(rng, owner.device)
