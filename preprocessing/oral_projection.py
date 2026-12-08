"""音频预测描述子的四轴相对运动投影与有向三值极性。

EMA 槽位顺序及坐标朝向、tMRI/UTI 描述子含义已按原始标注代码核对，
来源 SHA 见 v3_contract.SENSOR_PROVENANCE。这里没有进行新歌手解剖校准：
输出只是局部去均值、正尺度稳健的可学习代理轨迹，不能解释成器官尺寸、
声区或肌肉活动。极性 0 是有效死区；低质量未知帧必须另用 mask 排除。
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from preprocessing.v3_contract import ObservationContract, load_observation_contract

ORAL_AXES = ('jaw_lip_aperture', 'tongue_constriction_glide',
             'pharyngeal_resonance_expansion', 'glottal_air_polarity')


def valid_runs(mask, boundary=None):
    """只在连续有效区域运算；可额外在清浊/音符边界切断统计支持。"""
    usable = np.asarray(mask, dtype=bool)
    if usable.ndim != 1:
        raise ValueError('连续段掩码必须是一维')
    groups = np.zeros(len(usable), dtype=np.int64) if boundary is None else np.asarray(boundary)
    if groups.shape != usable.shape:
        raise ValueError('分段边界与掩码长度不符')
    start = None
    for index in range(len(usable)):
        if start is not None and (not usable[index] or groups[index] != groups[index - 1]):
            yield start, index
            start = None
        if usable[index] and start is None:
            start = index
    if start is not None:
        yield start, len(usable)


def local_standardize(values, weights, *, window_frames: int, delta_frames: int, boundary=None):
    """加权局部去均值 + 段内稳健尺度；差分保留原运动方向。

    极性使用原描述子的尺度归一化变化，不对局部残差再求导。否则线性张口
    在对称滑窗去均值后会变成近零，错误地被当成稳定不动。尺度来自真实
    有效值局部窗的 10--90 分位跨度，不引入跨歌手毫米/像素固定零点。
    """
    x = np.asarray(values, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    if x.ndim != 1 or w.shape != x.shape:
        raise ValueError('局部归一化需要同形一维值和权重')
    z, delta, delta_weight = (np.zeros(len(x), dtype=np.float64) for _ in range(3))
    half = max(1, window_frames // 2)
    span_frames = max(1, delta_frames)
    for first, last in valid_runs((w > 0) & np.isfinite(x), boundary):
        segment, score = x[first:last], w[first:last]
        low, high = np.quantile(segment, [.1, .9])
        scale = float(high - low)
        # 全段恒定确实是稳定运动零值；不以极小除数放大 float32 量化误差。
        if scale <= 1e-8:
            if last - first > span_frames:
                delta_weight[first + span_frames:last] = np.minimum(
                    score[span_frames:], score[:-span_frames])
            continue
        # 在相对本段首值的坐标中累积，减轻大静态偏置的相消误差。
        centered = segment - segment[0]
        pw = np.r_[0., np.cumsum(score)]
        px = np.r_[0., np.cumsum(centered * score)]
        indices = np.arange(len(segment))
        left, right = np.maximum(0, indices - half), np.minimum(len(segment), indices + half + 1)
        mean = (px[right] - px[left]) / np.maximum(pw[right] - pw[left], 1e-12)
        # 局部稳健尺度避免同样 60ms 的运动随整句长度增加而被吞进死区。
        # 这里只在本段内复制边缘取分位数，绝不跨低质量缺口或清浊边界。
        neighborhoods = np.lib.stride_tricks.sliding_window_view(
            np.pad(centered, (half, half), mode='edge'), 2 * half + 1)
        q10, q90 = np.quantile(neighborhoods, [.1, .9], axis=1)
        local_scale = np.maximum(q90 - q10, scale * 1e-4)
        z[first:last] = np.tanh(2. * (centered - mean) / local_scale)
        if len(segment) > span_frames:
            delta[first + span_frames:last] = (segment[span_frames:] - segment[:-span_frames]) / local_scale[span_frames:]
            delta_weight[first + span_frames:last] = np.minimum(score[span_frames:], score[:-span_frames])
    return z, delta, delta_weight


@dataclass(frozen=True)
class OralProjectionConfig:
    """阈值是工程死区与分数门槛，不是校准概率或人体阈值。"""
    min_quality: float = .25
    voiced_threshold: float = .5
    min_pitch_mass: float = .15
    local_window_s: float = .6
    polarity_span_s: float = .06
    deadzone: float = .05

    def __post_init__(self):
        if (not all(np.isfinite(v) for v in self.__dict__.values())
                or not 0 <= self.min_quality <= 1 or not 0 <= self.voiced_threshold <= 1
                or not 0 <= self.min_pitch_mass <= 1 or self.local_window_s <= 0
                or self.polarity_span_s <= 0 or self.deadzone <= 0):
            raise ValueError('口腔投影参数包含非法阈值或时窗')


def project_oral_actions(observations, quality_scores, valid_frames, *, pitch,
                         frame_period_s: float, contract: ObservationContract | None = None,
                         config: OralProjectionConfig | None = None, signal_mask=None) -> dict:
    """返回 [T,4] 连续轴、{-1,0,+1} 极性及各自 mask/weight。

    前三轴只在可靠有声片段内生成；第四轴保留清辅音/气口的非周期证据，
    但静音或 pitch 无效不能被伪标成清音。所有平滑与差分都在连续支持内。
    """
    contract = contract or load_observation_contract()
    config = config or OralProjectionConfig()
    if not np.isfinite(frame_period_s) or frame_period_s <= 0:
        raise ValueError('frame_period_s 必须是正数')
    obs, quality, mask = contract.mask(observations, quality_scores, valid_frames,
                                       min_quality=config.min_quality)
    n = len(obs)
    pitch_valid = np.asarray(pitch['valid_frames'])
    probability = np.asarray(pitch['voicing_probability'], dtype=np.float64)
    mass = np.asarray(pitch['local_probability_mass'], dtype=np.float64)
    logit = np.asarray(pitch.get('voicing_logit', np.log(np.maximum(probability, 1e-6))
                                 - np.log(np.maximum(1. - probability, 1e-6))), dtype=np.float64)
    if (pitch_valid.dtype != np.bool_ or any(v.shape != (n,) for v in (pitch_valid, probability, mass, logit))):
        raise ValueError('pitch 必须先对齐到口腔投影的同一帧网格')
    signal = np.ones(n, dtype=bool) if signal_mask is None else np.asarray(signal_mask)
    if signal.dtype != np.bool_ or signal.shape != (n,):
        raise ValueError('signal_mask 必须是 bool [T]')
    pitch_valid = (pitch_valid & signal & np.isfinite(probability) & np.isfinite(mass)
                   & np.isfinite(logit) & (probability >= 0) & (probability <= 1)
                   & (mass >= 0) & (mass <= 1))
    voiced = probability >= config.voiced_threshold
    geometry_gate = pitch_valid & voiced & (mass >= config.min_pitch_mass)
    boundaries = voiced.astype(np.int8)
    window = max(3, round(config.local_window_s / frame_period_s))
    lag = max(1, round(config.polarity_span_s / frame_period_s))

    def component(indices, coefficients, *, gate=geometry_gate):
        indices = np.asarray(indices)
        good = mask[:, indices].all(axis=1) & gate
        score = np.where(good, quality[:, indices].min(axis=1), 0).astype(np.float64)
        values = np.where(mask[:, indices], obs[:, indices], 0).astype(np.float64) @ np.asarray(coefficients)
        z, delta, delta_w = local_standardize(values, score, window_frames=window,
            delta_frames=lag, boundary=boundaries)
        return z, delta, score, delta_w

    # 101 + 3*slot + coord；UL_y/LL_y/LI_y 分别是 111/114/117。
    # tMRI 13+0 与 13+2 均为开口增大正向，不能误用前突或喉位槽位。
    jaw = [component([111, 114], [1., -1.]), component([117], [-1.]),
           component([13], [1.]), component([15], [1.])]
    # 净双唇间距占 55%，下切牙只占 10%；下颌未合拢不能覆盖已收窄的唇口。
    # 各描述子先在原有连续支持内独立归一，权重不混用毫米与图像暗度。
    jaw_importance = (.55, .10, .25, .10)
    # EMA 的 UL_x/LL_x 为 110/113，+X 向前。tMRI profile[0]（obs[13]）
    # 确为前唇气道暗腔；profile[1] 是前突边缘，不能误称它为气道开度。
    # 只在“相对前突”和“相对前唇收窄”同时出现时扣减，避免把张嘴前伸
    # 或单独下颌运动判成闭口。常量描述子仍是相对稳态，绝非绝对闭嘴标签。
    protrusion = component([110, 113], [.5, .5])
    front_lip = jaw[2]
    closure_weight = np.minimum(protrusion[2], front_lip[2])
    closure = np.maximum(protrusion[0], 0.) * np.maximum(-front_lip[0], 0.)
    closure = np.where(closure_weight > 0, closure, 0.)
    # 极性使用扣减项本身的有向变化，仍由同一死区决定 -1/0/+1。
    # 固定有界扣减不能经二次稳健归一而把微小噪声放大成完整闭合。
    closure_delta = np.zeros(n, dtype=np.float64)
    closure_delta_weight = np.zeros(n, dtype=np.float64)
    for first, last in valid_runs(closure_weight > 0, boundaries):
        if last - first > lag:
            closure_delta[first + lag:last] = closure[first + lag:last] - closure[first:last - lag]
            closure_delta_weight[first + lag:last] = np.minimum(
                closure_weight[first + lag:last], closure_weight[first:last - lag])
    # UTI 是交错 xy 的 32 点曲线，前端是 x 大的一侧；前 8 点偏后、后 8 点偏前。
    # 所有正方向均来自已核对的 +X 向前 / +Y 向上约定。
    uti_front_y = list(range(37 + 2 * 24 + 1, 101, 2))
    uti_back_y = list(range(38, 37 + 2 * 8, 2))
    tongue = [component([101, 104, 107], [1/3] * 3),
              component([102, 105, 108], [1/3] * 3),
              component(uti_front_y + uti_back_y, [1/8] * 8 + [-1/8] * 8),
              component([16, 20], [1., -1.]), component([17, 21], [1., -1.])]
    # tMRI 咽腔槽位 + 最低 HF 谐波带 + pitch 局部质量：只解释为相对代理。
    pharynx = [component([23, 24], [.5, .5]), component([5], [1.])]
    pharynx_gate = mask[:, [23, 24, 5]].all(axis=1) & geometry_gate

    # 仅使用真实覆盖且质量合格的 HF 成对通道。不能用被屏蔽高频带的零占位。
    pair_mask = mask[:, 5:9] & mask[:, 9:13]
    pair_quality = np.where(pair_mask, np.minimum(quality[:, 5:9], quality[:, 9:13]), 0)
    total = pair_quality.sum(axis=1)
    contrast = (np.where(pair_mask, obs[:, 5:9] - obs[:, 9:13], 0) * pair_quality).sum(axis=1)
    contrast = np.divide(contrast, total, out=np.zeros(n), where=total > 0)
    glottal_good = pitch_valid & mask[:, 2] & (total > 0)
    glottal_weight = np.where(glottal_good, np.minimum(quality[:, 2],
        np.divide(total, np.maximum(pair_mask.sum(axis=1), 1))), 0)
    # CQ 的变化率只在同一清浊连续段内计算，避免清辅音->元音被跨界平滑。
    cq_z, cq_delta, cq_dw = local_standardize(obs[:, 2], np.where(glottal_good, quality[:, 2], 0),
        window_frames=window, delta_frames=lag, boundary=boundaries)
    glottal_raw = np.tanh(contrast / 12.) + .35 * np.tanh(logit / 3.) + .15 * np.tanh(cq_delta)
    glottal_z, _, _ = local_standardize(glottal_raw, glottal_weight,
        window_frames=window, delta_frames=lag, boundary=boundaries)
    # F0 变化速度作为稳定性降权，不把升调/降调随意解释为声门闭合方向。
    if 'log2_f0_hz' in pitch:
        logf = np.asarray(pitch['log2_f0_hz'], dtype=np.float64)
        if logf.shape != (n,):
            raise ValueError('log2_f0_hz 帧数不符')
        stability = np.ones(n)
        for a, b in valid_runs(glottal_good & voiced & np.isfinite(logf), boundaries):
            if b - a > 1:
                speed = np.abs(np.gradient(logf[a:b], frame_period_s))
                stability[a:b] = 1. / (1. + speed / 12.)
        glottal_weight *= stability

    values = np.zeros((n, 4), dtype=np.float32)
    weights = np.zeros_like(values)
    polarity = np.zeros((n, 4), dtype=np.int64)
    polarity_weights = np.zeros_like(values)
    for axis, components in enumerate((jaw, tongue, pharynx)):
        importance = jaw_importance if axis == 0 else (1.,) * len(components)
        components = [(c[0], c[1], c[2] * factor, c[3] * factor)
                      for c, factor in zip(components, importance, strict=True)]
        sum_w = sum(c[2] for c in components)
        sum_dw = sum(c[3] for c in components)
        z = sum(c[0] * c[2] for c in components) / np.maximum(sum_w, 1e-12)
        delta = sum(c[1] * c[3] for c in components) / np.maximum(sum_dw, 1e-12)
        if axis == 0:
            # 低质量/未知前突证据只撤销扣减，不伪造闭口，也不取消其余有效开度。
            z -= .35 * closure * np.minimum(1., closure_weight / np.maximum(sum_w, 1e-12))
            delta -= .35 * closure_delta * np.minimum(
                1., closure_delta_weight / np.maximum(sum_dw, 1e-12))
        good = sum_w > 0
        dgood = sum_dw > 0
        if axis == 2:
            good &= pharynx_gate
            dgood &= pharynx_gate
        values[:, axis] = np.where(good, np.clip(z, -1, 1), 0)
        weights[:, axis] = np.where(good, sum_w / sum(importance), 0)
        polarity[:, axis] = np.where(dgood, np.where(delta > config.deadzone, 1,
                                                     np.where(delta < -config.deadzone, -1, 0)), 0)
        polarity_weights[:, axis] = np.where(dgood, sum_dw / sum(importance), 0)
    values[:, 3] = np.where(glottal_good, glottal_z, 0)
    weights[:, 3] = glottal_weight
    # 声门轴有明确的谐波-非周期 dB 零锚点，极性表示当帧实声/清擦主导。
    # 其余三轴的极性表示局部变化方向；不从跨歌手静态毫米值给类别标签。
    evidence = contrast / 12. + .35 * np.tanh(logit / 3.) + .15 * np.tanh(cq_delta)
    polarity[:, 3] = np.where(glottal_good, np.where(evidence > .15, 1,
                                                   np.where(evidence < -.15, -1, 0)), 0)
    polarity_weights[:, 3] = glottal_weight
    return {'oral_projection': values, 'oral_polarity': polarity,
            'oral_mask': weights > 0, 'oral_weight': weights,
            'oral_polarity_mask': polarity_weights > 0,
            'oral_polarity_weight': polarity_weights}


# 外部调用可使用更短的接口名；与项目统一 extract_features 不混用。
extract_oral_projection = project_oral_actions
