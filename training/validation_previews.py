"""验证媒体绘图。只读已生成的值，使用 TensorBoard 已依赖的 Pillow。"""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

from basics.controls import CATEGORIES, CONTINUOUS, CONTROL_DIM, denormalize_array
from preprocessing.periodicity import ACOUSTIC_NAMES, BANDS_HZ, MASK_NAMES, SCORE_NAMES


_REFERENCE = '#2374bd'
_PREDICTION = '#d4503d'
_SCORE = '#748299'
_INK = '#212b37'
_GRID = '#dfe5ed'
_CATEGORY_COLORS = (_REFERENCE, _PREDICTION, '#12845f', '#8655aa')
_WIDTH, _HEIGHT = 1100, 340
_LEFT, _RIGHT, _TOP, _BOTTOM = 76, _WIDTH - 24, 76, _HEIGHT - 46


class _Plot:
    """固定画布和时间轴；使用独立的横纵单位，图片无需额外渲染后端。"""

    def __init__(self, title, duration, legend, *, compact=False):
        width, height = (550, 204) if compact else (_WIDTH, _HEIGHT)
        self.right, self.bottom = width - 24, height - 46
        self.image = Image.new('RGB', (width, height), 'white')
        self.draw = ImageDraw.Draw(self.image)
        self.font = ImageFont.load_default(size=14)
        self.duration = float(duration)
        self.text((16, 12), title, font=ImageFont.load_default(size=22))
        for index, (color, name) in enumerate(legend):
            x = _LEFT + index * (215 if compact else 260)
            self.draw.line((x, 53, x + 22, 53), fill=color, width=3)
            self.text((x + 30, 53), name, anchor='lm')
        for time in np.linspace(0, self.duration, 6):
            x = self.x(time)
            self.draw.line((x, _TOP, x, self.bottom), fill=_GRID)
            self.text((x, self.bottom + 8), f'{time:.2f}', anchor='mt')
        self.text((self.right, height - 6), 'Time (s)', anchor='rs')

    def text(self, point, text, *, fill=_INK, font=None, anchor=None):
        self.draw.text(point, text, fill=fill, font=font or self.font, anchor=anchor)

    def x(self, time):
        return _LEFT + (self.right - _LEFT) * time / self.duration

    def y_axis(self, lower, upper, ticks):
        def y(value):
            return self.bottom - (self.bottom - _TOP) * (value - lower) / (upper - lower)

        for tick in ticks:
            height = y(tick)
            self.draw.line((_LEFT, height, self.right, height), fill=_GRID)
            self.text((_LEFT - 7, height), f'{tick:g}', anchor='rm')
        return y

    def curve(self, values, valid, seconds_per_frame, y, color, width=2):
        # 清音、休止和未知段之间断线；单帧音也有可见的样点。
        edges = np.flatnonzero(np.diff(np.pad(valid, (1, 1))))
        for start, end in edges.reshape(-1, 2):
            points = [(self.x((index + .5) * seconds_per_frame), y(values[index]))
                      for index in range(start, end)]
            if len(points) == 1:
                x, height = points[0]
                self.draw.ellipse((x - 2, height - 2, x + 2, height + 2), fill=color)
            else:
                self.draw.line(points, fill=color, width=width)

    def pixels(self):
        return np.asarray(self.image)


def _duration_plot(reference, generated, phones, seconds_per_frame):
    # 零帧音素保留在边界上。预测使用模型评估的连续帧数，不用真实总长重标定。
    edges = [np.r_[0., np.cumsum(durations, dtype=np.float64) * seconds_per_frame]
             for durations in (reference, generated)]
    span = max(edges[0][-1], edges[1][-1], seconds_per_frame)
    plot = _Plot('Phoneme durations and boundaries', span,
                 ((_REFERENCE, 'Reference durations'), (_PREDICTION, 'Predicted durations')))
    bands = ((103, 159), (214, 270))
    for expected, estimated in zip(edges[0][1:], edges[1][1:], strict=True):
        plot.draw.line((plot.x(expected), bands[0][1], plot.x(estimated), bands[1][0]), fill='#bfc8d3')
    for boundaries, color, (top, bottom) in zip(edges, (_REFERENCE, _PREDICTION), bands, strict=True):
        for index, (start, end) in enumerate(zip(boundaries[:-1], boundaries[1:], strict=True)):
            left, right = plot.x(start), plot.x(end)
            plot.draw.line((left, top, left, bottom), fill=color, width=2)
            label = str(phones[index])
            available = right - left
            if available >= plot.draw.textlength(label, font=plot.font) + 3:
                plot.text(((left + right) / 2, (top + bottom) / 2), label, fill=color, anchor='mm')
        boundary = plot.x(boundaries[-1])
        plot.draw.line((boundary, top, boundary, bottom), fill=color, width=2)
    return plot.pixels()


def _pitch_plot(reference, generated, score, valid, rest, seconds_per_frame):
    observed = valid & (reference > 0)
    predicted = valid & (generated > 0) & ~rest
    pitched = valid & ~rest
    # 0 Hz 是清音标志，在无效点使用安全占位，仅在对应掩码内绘制。
    first = 69 + 12 * np.log2(np.where(observed, reference, 440.) / 440.)
    second = 69 + 12 * np.log2(np.where(predicted, generated, 440.) / 440.)
    shown = np.r_[first[observed], second[predicted], score[pitched]]
    lower = int(np.floor(shown.min())) - 1 if shown.size else 66
    upper = int(np.ceil(shown.max())) + 1 if shown.size else 72
    interval = max(1, int(np.ceil((upper - lower) / 12)))
    plot = _Plot('Pitch (MIDI semitones)', len(valid) * seconds_per_frame,
                 ((_SCORE, 'Score'), (_REFERENCE, 'Recorded F0 (RMVPE)'), (_PREDICTION, 'Predicted F0')))
    y = plot.y_axis(lower, upper, range(lower, upper + 1, interval))
    # 在连续同音高的谱面段画条带。休止和模型不可见帧不会被画成音符。
    changes = np.flatnonzero(np.diff(np.r_[np.nan, np.where(pitched, score, np.nan), np.nan]))
    for start, end in zip(changes[:-1], changes[1:], strict=True):
        if pitched[start]:
            plot.draw.rectangle((plot.x(start * seconds_per_frame), y(score[start] + .35),
                                 plot.x(end * seconds_per_frame), y(score[start] - .35)), outline=_SCORE)
    plot.curve(first, observed, seconds_per_frame, y, _REFERENCE)
    plot.curve(second, predicted, seconds_per_frame, y, _PREDICTION)
    return plot.pixels()


def _voicing_plot(reference, generated, valid, seconds_per_frame):
    plot = _Plot('Voicing', len(valid) * seconds_per_frame,
                 ((_REFERENCE, 'Recorded voicing (RMVPE)'), (_PREDICTION, 'Predicted voicing score'),
                  (_SCORE, 'Decision threshold')))
    y = plot.y_axis(-.05, 1.05, (0, .25, .5, .75, 1))
    plot.draw.line((_LEFT, y(.5), _RIGHT, y(.5)), fill=_SCORE)
    plot.curve(reference, valid, seconds_per_frame, y, _REFERENCE)
    plot.curve(generated, valid, seconds_per_frame, y, _PREDICTION)
    return plot.pixels()


def _frame_values(tensor, local, frames):
    return tensor[local, :frames].detach().float().cpu().numpy()


def _vocal_plot(title, bounds, series, seconds_per_frame, *, compact=False):
    """沿实际帧时钟绘图。无效参考断线，实际超出建议范围的模型值仍显示。"""
    frames = len(series[0][0])
    plot = _Plot(title, frames * seconds_per_frame,
                 tuple((color, label) for _, _, color, label in series), compact=compact)
    lower, upper = bounds
    for values, valid, _, _ in series:
        finite = values[valid & np.isfinite(values)]
        if finite.size:
            lower = min(lower, float(finite.min()))
            upper = max(upper, float(finite.max()))
    y = plot.y_axis(lower, upper, np.round(np.linspace(lower, upper, 5), 2))
    for values, valid, color, _ in series:
        plot.curve(values, valid & np.isfinite(values), seconds_per_frame, y, color)
    return plot.image


def _panel_grid(panels):
    """将同类参数放在同一张图，每个参数保留自己的单位和纵轴。"""
    width, height = panels[0].size
    grid = Image.new('RGB', (2 * width, ((len(panels) + 1) // 2) * height), 'white')
    for index, panel in enumerate(panels):
        grid.paste(panel, ((index % 2) * width, (index // 2) * height))
    return np.asarray(grid)


def vocal_state_previews(monitor, tag, step, state, valid, seconds_per_frame, *, source):
    """展示实际用于规划或合成的状态，具名控制使用接口单位和原注册顺序。"""
    continuous = denormalize_array(state[:, :CONTROL_DIM])
    panels = []
    for axis, spec in enumerate(CONTINUOUS):
        name = spec.name.removesuffix('_hz').removesuffix('_cents')
        title = f"{name.replace('_', ' ').capitalize()} ({spec.unit})"
        panels.append(_vocal_plot(title, (spec.lower, spec.upper),
            [(continuous[:, axis], valid, _PREDICTION, source)], seconds_per_frame, compact=True))
    monitor.log_image(f'{tag}/vocal/continuous', _panel_grid(panels), step)

    start = CONTROL_DIM
    for name, categories in CATEGORIES.items():
        series = [(state[:, start + channel], valid, color, label.capitalize())
                  for channel, (label, color) in enumerate(zip(categories, _CATEGORY_COLORS))]
        title = f'{name.capitalize()} weights - {source}'
        monitor.log_image(f'{tag}/vocal/{name}', np.asarray(
            _vocal_plot(title, (0., 1.), series, seconds_per_frame)), step)
        start += len(categories)


def _variance_vocal_previews(monitor, tag, step, batch, prediction, frame, valid, rest, seconds_per_frame):
    vocal_state_previews(monitor, tag, step, frame(prediction['state']), valid,
                         seconds_per_frame, source='VAR model state')

    # 对照同一个训练目标和有效域。周期性分数与实唱 F0／清浊标签各走自己的图。
    periodic = frame(prediction['periodicity_logits'].float().sigmoid())
    scores = frame(batch['analysis_scores'])[:, SCORE_NAMES.index('periodicity_proxy')]
    known = frame(batch['analysis_masks'])[:, MASK_NAMES.index('consensus_known')].astype(bool)
    on_note = valid & ~rest
    monitor.log_image(f'{tag}/vocal/periodicity_proxy', np.asarray(_vocal_plot(
        'Periodicity proxy (score)', (0., 1.),
        [(scores, on_note & known, _REFERENCE, 'Recording proxy target'),
         (periodic, on_note, _PREDICTION, 'VAR prediction')], seconds_per_frame)), step)

    observed = frame(batch['analysis_acoustic'])
    supported = frame(batch['analysis_acoustic_valid']).astype(bool)
    quality = frame(batch['analysis_acoustic_quality'])
    predicted = frame(prediction['proxy']).copy()
    # 反解 SplitObjective 对声学代理的标准化。接触商是录音分析代理，使用独立单位。
    predicted[:, :1] = (predicted[:, :1] + 1.) / 2.
    predicted[:, 1:] = 25. * predicted[:, 1:] - 65.
    panels = []
    for channel, name in enumerate(ACOUSTIC_NAMES):
        if name == 'egg_contact_quotient':
            title, bounds = 'Estimated contact quotient (ratio)', (0., 1.)
        else:
            low, high = BANDS_HZ[int(name.rsplit('_', 1)[1])]
            band = 'Harmonic' if name.startswith('hf_harmonic_') else 'Interharmonic'
            title, bounds = f'{band} {low/1000:g}-{high/1000:g} kHz (dB)', (-120., 0.)
        reference_valid = valid & supported[:, channel] & (quality[:, channel] > 0.)
        panels.append(_vocal_plot(title, bounds,
            [(observed[:, channel], reference_valid, _REFERENCE, 'Recording proxy target'),
             (predicted[:, channel], valid, _PREDICTION, 'VAR prediction')], seconds_per_frame, compact=True))
    monitor.log_image(f'{tag}/vocal/acoustic_proxies', _panel_grid(panels), step)

    # 画总 F0 使用的分量。未发声的帧没有可听见的音高调制。
    sounding = on_note & frame(prediction['voiced']).astype(bool)
    monitor.log_image(f'{tag}/vocal/pitch_components', np.asarray(_vocal_plot(
        'Model pitch modulation (cents)', (-100., 100.),
        [(frame(prediction['transition_cents']), sounding, _REFERENCE, 'Note transition'),
         (frame(prediction['vibrato_cents']), sounding, _PREDICTION, 'Vibrato component')],
        seconds_per_frame)), step)


def variance_previews(runner, batch, prediction, index):
    """保留验证的固定顺序、乐谱时钟、真实帧长及音素事件。"""
    settings = runner.config.training
    seconds_per_frame = runner.config.audio['hop_size'] / runner.config.audio['sample_rate']
    for local in range(min(len(batch['frame_lengths']), settings.num_valid_plots - index)):
        frames = int(batch['frame_lengths'][local])
        token_count = int(batch['token_lengths'][local])

        def frame(tensor):
            return _frame_values(tensor, local, frames)

        tokens = batch['tokens'][local, :token_count].tolist()
        phones = (batch['manifest_record'][local] or {}).get('phones', tokens)
        if len(phones) != token_count:
            phones = tokens
        reference_duration = batch['token_durations'][local, :token_count].detach().cpu().numpy()
        generated_duration = torch.expm1(
            prediction['duration_logits'][local, :token_count].detach().float().clamp(0., 10.)).cpu().numpy()
        valid = frame(batch['frame_mask']).astype(bool)
        rest = frame(batch['note_rest']).astype(bool)
        threshold = runner.model.voicing_logit_threshold
        voicing = frame((prediction['voiced_logits'].float() - threshold).sigmoid())
        tag = f'preview/sample_{index:02d}'
        step = runner.progress['step']
        runner.tensorboard.log_image(f'{tag}/duration', _duration_plot(
            reference_duration, generated_duration, phones, seconds_per_frame), step)
        runner.tensorboard.log_image(f'{tag}/pitch', _pitch_plot(
            frame(batch['f0']), frame(prediction['f0']), frame(batch['note_midi']), valid, rest,
            seconds_per_frame), step)
        runner.tensorboard.log_image(f'{tag}/voicing', _voicing_plot(
            frame(batch['voiced']), np.where(rest, 0., voicing), valid, seconds_per_frame), step)
        _variance_vocal_previews(runner.tensorboard, tag, step, batch, prediction, frame, valid, rest,
                                 seconds_per_frame)
        index += 1
    return index


def mel_error_image(reference, generated, valid):
    """用固定 dB 色阶画绝对对数 Mel 差值，保留原时间轴与未覆盖帧的位置。"""
    # 本项目的谱是自然对数幅度。固定 0–30 dB 范围便于跨样本和训练步比较。
    error_db = (generated - reference).abs().numpy() * (20. / np.log(10.))
    normalized = np.clip(error_db / 30., 0., 1.).T[::-1]
    channels = np.stack((np.sqrt(normalized), normalized, normalized ** 2), axis=-1)
    channels[:, ~valid.cpu().numpy()] = (0.22, 0.24, 0.29)
    return np.ascontiguousarray(channels * 255, dtype=np.uint8)
