"""VAR 验证图，只读取当前单句的 EMA 输出，不做二次推理或音频合成。"""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from basics.contract import STATE_FIELDS, STATE_SLICES, STATE_INDEX, decode_state


# 沿用 v2 的同轴绘图规则和配色，清浊阈值按当前检查点的配置取值。
_REFERENCE = '#2374bd'
_PREDICTION = '#d4503d'
_SCORE = '#748299'
_INK = '#212b37'
_GRID = '#dfe5ed'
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


def _voicing_plot(reference, generated, valid, observed, seconds_per_frame, threshold):
    plot = _Plot('Voicing', len(valid) * seconds_per_frame,
                 ((_REFERENCE, 'Recorded voicing (RMVPE)'), (_PREDICTION, 'Predicted voicing score'),
                  (_SCORE, 'Decision threshold')))
    y = plot.y_axis(-.05, 1.05, (0, .25, .5, .75, 1))
    plot.draw.line((_LEFT, y(threshold), _RIGHT, y(threshold)), fill=_SCORE)
    plot.curve(reference, observed, seconds_per_frame, y, _REFERENCE)
    plot.curve(generated, valid, seconds_per_frame, y, _PREDICTION)
    return plot.pixels()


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


def variance_plots(batch, prediction, config, vocabulary):
    """验证器按固定顺序逐句调用，所有曲线使用同一个帧时钟。

    只搬运绘图所需的字段。先在 CPU 将混合精度转为 float32，保留布尔掩码，
    避免逐个物理轴同步显卡，也不在显示逻辑中修改模型张量。
    """
    if batch['frame_mask'].shape[0] != 1:
        raise ValueError('VAR 预览必须使用单句验证批次')

    def values(tensor):
        row = tensor[0].detach().cpu()
        return (row.float() if row.is_floating_point() else row).numpy()

    seconds = config.audio['hop_size'] / config.audio['sample_rate']
    valid = values(batch['frame_mask'])
    if 'audio_frame_mask' in batch:
        valid = valid & values(batch['audio_frame_mask'])
    rest = values(batch['note_rest'])
    weights = values(batch['state_weight'])

    def observed(axis):
        key = axis + '_mask'
        support = values(batch[key]) if key in batch else weights[:, STATE_INDEX[axis]] > 0
        return valid & support

    # 等价音素可能共用一个编号，只给唯一可辨的发音标名，避免误标语种。
    names = {}
    for phone, index in vocabulary.items():
        names.setdefault(index, set()).add(phone.split(':')[-1])
    labels = ['/'.join(sorted(names.get(k, {str(k)}))) for k in batch['tokens'][0].tolist()]
    yield 'duration', _duration_plot(values(batch['token_durations']), values(prediction['durations']),
                                     labels, seconds)
    reference = np.where(observed('f0'), values(batch['f0']), 0.)
    yield 'pitch', _pitch_plot(reference, values(prediction['f0']), values(batch['note_midi']),
                               valid, rest, seconds)
    score = np.where(rest, 0., values(prediction['voiced_logits'].float().sigmoid()))
    yield 'voicing', _voicing_plot(values(batch['voiced']), score, valid, observed('voiced'),
                                   seconds, config.model.voicing_threshold)

    # 将 32 维状态解码回物理单位。缺测参考曲线断线，预测曲线仍按有效帧显示。
    ref, est = (decode_state(t.detach().cpu().float()) for t in (batch['state_target'], prediction['state']))
    for group, indices in STATE_SLICES.items():
        panels = []
        for k in range(indices.start, indices.stop):
            field = STATE_FIELDS[k]
            if field.name in ('f0', 'voiced'):
                continue
            support = valid & (weights[:, k] > 0)
            a, b = values(ref[field.name]), values(est[field.name])
            legend = 'Reference' if support.any() else 'No reference'
            series = [(a, support, _REFERENCE, legend), (b, valid, _PREDICTION, 'Predicted')]
            panels.append(_vocal_plot(f'{field.name} ({field.unit})', (field.lower, field.upper),
                                      series, seconds, compact=True))
        if panels:
            yield 'vocal/' + group, _panel_grid(panels) if len(panels) > 1 else np.asarray(panels[0])
