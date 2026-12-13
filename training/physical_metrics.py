"""H.3 独立验证指标：逐帧测量、逐句 GT 强弱分层和可合并 JSON。

Runner 接口（每句或同形 batch 均可）：
    wave = waveform_physical_metrics(predicted_or_none, target, f0, voiced, mask)
    state = state_physical_metrics(output, batch)
    waves = aggregate_physical_metrics([wave, ...])
    states = aggregate_state_physical_metrics([state, ...])
    tb = metric_scalars(waves)  # 调用端自行加 waveform/state 命名空间。

两类结果均有 schema_version/kind/definitions/available/counts、pred/gt、
metric_counts/paired_counts/delta_counts/paired/samples。pred/gt 的 all、soft、
loud 是逐帧算术均值；样本保存 statistics 中的 sum/count，可经 JSON 往返后
再次合并。paired 只比较两侧同帧有效的交集，防止预测清浊变化改变 GT 对照。

分位数仅由每句 GT 有声有效帧的实测 RMS 决定，线性分位插值；soft<=p25，
loud>=p75，相同 RMS 时允许两组重叠。波形 RMS 为每个完整 hop 的均方根，
不跨前文、清音或 padding。状态优先读取同批 GT 波形；没有波形时只允许用
有真实正权重的 GT dyn_log_rms 解码 exp(log_rms)，来源逐句保留，不读预测
RMS，也不以中性编码补未知标签。缓存 RMS 的 40ms 平滑定义与 hop RMS 不同。

波形复用 H.1 的 4096 点周期/谱测量：H1-H2 未做共振峰校正；PVR 是同带
kF0 峰与 (k+0.5)F0 谷的 20log10 幅值差逐谐波均值；SF 为 2.4--4.5kHz
单边功率谱平方和 / 全部单边谱功率的 10log10 比值，非绝对 dBFS。状态的
dyn_sf_ring 则是相对 0.1--1kHz 的 dB，不能冒充波形 SF。完整谱带未达到
Nyquist、分析窗不完整/混入清音、非有限值、F0<40Hz 或零能量均不补真值。
分析幅值下限沿用 H.1 的 1e-7，因此极弱谐波/PVR 有数值截底限制。

所有 soft_to_loud_delta 均为 loud-soft：先在每句两组均有有效指标时计算，
再对这些句子的差值等权平均，delta_counts 给出有效句数。其它均值按有效
帧 sum/count 合并。空组值为 None，计数为 0；缺失预测与静音不伪造指标 0。
available 仅表示是否提供该侧数据，不能替代逐指标有效计数。

计算仅用于验证，detach 后在 CPU FP64 分块分析；不保留梯度、不改全局线程
或 RNG。metric_scalars 只展开汇总数值（含计数/配对结果），跳过逐句、定义、
None 和非有限值，不产生字符串或 Tensor。此模块不启动声码器或训练。
"""
from __future__ import annotations

from copy import deepcopy
import math
from numbers import Real

import torch

from basics.contract import (HF_APERIODIC_NAMES, HF_HARMONIC_NAMES, STATE_DIM,
                             STATE_FIELDS, STATE_INDEX, decode_state)
from training.context import loss_frame_mask
from training.waveform_losses import harmonic_spectral_statistics, lf_cycle_coherence

__all__ = ['waveform_physical_metrics', 'state_physical_metrics',
           'aggregate_physical_metrics', 'aggregate_state_physical_metrics', 'metric_scalars']

_GROUPS = ('all', 'soft', 'loud')
_SIDES = ('pred', 'gt', 'paired_pred', 'paired_gt')
_SIZE = 4096
_CHUNK = 96
_WAVE_NAMES = ('lf_cycle_coh', 'pvr_2_4p5k_db', 'pvr_4p5_10k_db', 'h1_h2_db', 'sf_db')
_WAVE_DELTAS = {'h1_h2_soft_to_loud_delta_db': 'h1_h2_db',
                'sf_soft_to_loud_delta_db': 'sf_db'}
_STATE_NAMES = ('egg_contact_quotient', 'dyn_log_rms', 'dyn_sf_ring',
                *HF_HARMONIC_NAMES, *HF_APERIODIC_NAMES)
_STATE_DELTAS = {
    'egg_contact_quotient_soft_to_loud_delta': 'egg_contact_quotient',
    'dyn_log_rms_soft_to_loud_delta': 'dyn_log_rms',
    'dyn_sf_ring_soft_to_loud_delta_db': 'dyn_sf_ring',
    **{name + '_soft_to_loud_delta_db': name for name in (*HF_HARMONIC_NAMES, *HF_APERIODIC_NAMES)},
}


def _definitions(kind, sample_rate=44100, hop=512):
    """把尺度写入结果；聚合拒绝把不同测量网格悄悄合并。"""
    result = {
        'revision': 'h3.physical_metrics.v1',
        'stratification': 'per_utterance_gt_voiced_rms_linear_p25_p75_inclusive',
        'waveform_rms': 'sqrt(mean(target[t*hop:(t+1)*hop]**2))',
        'means': 'valid_frame_sum_div_count',
        'deltas': 'mean_of_valid_utterance_loud_minus_soft; counts_are_utterances',
        'ties': 'soft_and_loud_may_overlap',
        'missing': 'None; counts=0; no_neutral_or_zero_imputation',
    }
    if kind == 'waveform':
        result.update(sample_rate=float(sample_rate), hop=hop, analysis_size=_SIZE,
            lf_cycle_coh='H.1 local FFT lowpass <=2000Hz, fractional lag=sr/f0, Pearson',
            pvr='H.1 mean_k(20log10(peak(k*f0)/valley((k+0.5)*f0))); full_band_required',
            h1_h2_db='20log10(H1/H2); local harmonic peaks; no_formant_correction',
            sf_db='10log10(sum_rfft_power_2400_4500Hz/sum_all_rfft_power)',
            support='whole_4096_sample_window_gt_voiced_and_masked; own_f0_and_voicing',
            f0_min_hz=40, amplitude_floor=1e-7)
    else:
        result.update(state_encoding='linear_minus_one_to_one_v3',
            units={field.name: field.unit for field in STATE_FIELDS if field.name in _STATE_NAMES},
            dyn_sf_ring='GT contract: 2.4-4.5kHz relative to 0.1-1kHz; not waveform sf_db',
            rms_fallback='exp(decoded_GT_dyn_log_rms), requires_positive_GT_axis_weight',
            support='GT_voiced & frame_mask & loss_frame_mask & audio_frame_mask & axis_weight>0')
    return result


def _tensor(value, name, *, boolean=False):
    """禁止广播和把浮点 NaN 当作 True；所有分析张量与训练图分离。"""
    if (not isinstance(value, torch.Tensor)
            or (boolean and value.dtype != torch.bool)
            or (not boolean and not value.is_floating_point())):
        raise ValueError(f'{name} 必须是' + (' bool Tensor' if boolean else '浮点 Tensor'))
    return value.detach().to(device='cpu', dtype=torch.bool if boolean else torch.float64)


def _grid(sample_rate, hop):
    if (isinstance(sample_rate, bool) or not isinstance(sample_rate, Real)
            or not math.isfinite(sample_rate) or sample_rate <= 0
            or type(hop) is not int or hop < 1):
        raise ValueError('sample_rate 必须为正有限数，hop 必须为正整数')


def _same(value, shape, name):
    if value.shape != shape:
        raise ValueError(f'{name} 必须严格同形 {tuple(shape)}，禁止广播')


def _observation_mask(batch, name):
    """兼容未单列观测范围的缓存；显式提供的掩码不得广播或隐式转型。"""
    frame = batch['frame_mask']
    value = batch.get(name, frame)
    if (not isinstance(value, torch.Tensor) or value.dtype != torch.bool
            or value.shape != frame.shape or value.device != frame.device):
        raise ValueError(f'{name} 必须与 frame_mask 同设备同形 bool[B,T]')
    return value


def _metric_frame_mask(batch):
    """强弱两张看板共用有清浊标注的真实音频范围，F0 缺测不取消响度观测。"""
    mask = loss_frame_mask(batch)
    if mask.ndim != 2:
        raise ValueError('frame_mask 必须是 bool [B,T]')
    return mask & _observation_mask(batch, 'audio_frame_mask') & _observation_mask(batch, 'voiced_mask')


def _complete_hops(waveform, mask, hop):
    """缓存保留原始尾数，只允许舍弃最后不足一个 hop 的样点。"""
    samples = mask.shape[1] * hop
    if (not isinstance(waveform, torch.Tensor) or waveform.ndim != 2
            or waveform.shape[0] != mask.shape[0] or not samples <= waveform.shape[1] < samples + hop):
        raise ValueError('H 缓存音频长度与完整 hop 帧数不同')
    return waveform[:, :samples]


def _rms(target, mask, hop):
    """每帧恰好一个真实 hop；先剔除无效样点，NaN padding 不进归约。"""
    _same(target, (mask.shape[0], mask.shape[1] * hop), 'GT waveform')
    blocks = target.reshape(*mask.shape, hop)
    finite = torch.isfinite(blocks).all(-1)
    clean = torch.where((mask & finite)[..., None], blocks, 0.)
    rms = clean.square().mean(-1).sqrt()
    return rms, mask & finite & torch.isfinite(rms)


def _strata(rms, visible):
    """每条样本独立算分位数；不按 batch 或预测响度重分层。"""
    valid = visible & torch.isfinite(rms) & (rms >= 0)
    if not valid.any():
        return {'p25_rms': None, 'p75_rms': None}, {name: valid.clone() for name in _GROUPS}
    q25, q75 = torch.quantile(rms[valid], rms.new_tensor([.25, .75]), interpolation='linear')
    return {'p25_rms': float(q25), 'p75_rms': float(q75)}, {
        'all': valid, 'soft': valid & (rms <= q25), 'loud': valid & (rms >= q75)}


def _wave_frames(wave, f0, voiced, mask, sample_rate, hop):
    """复用 H.1 公共物理量；保留相邻上下文但只提交当前块的逐帧值。

    额外上下文覆盖完整分析窗，因此分块和整句测量相同；全局掩码断点
    原样传入，既不跨清音滤波，也不让未计分前文改变有效窗结果。
    """
    frames = mask.numel()
    values = {name: torch.zeros(frames, dtype=torch.float64) for name in _WAVE_NAMES}
    valid = {name: torch.zeros(frames, dtype=torch.bool) for name in _WAVE_NAMES}
    context = math.ceil((_SIZE // 2) / hop) + 1
    for start in range(0, frames, _CHUNK):
        end = min(frames, start + _CHUNK)
        a, b = max(0, start - context), min(frames, end + context)
        arguments = (wave[None, a * hop:b * hop], f0[None, a:b],
                     voiced[None, a:b], mask[None, a:b])
        options = {'sample_rate': sample_rate, 'hop': hop, 'size': _SIZE}
        coh, coherent = lf_cycle_coherence(*arguments, **options)
        spectrum = harmonic_spectral_statistics(*arguments, **options)
        local = slice(start - a, end - a)
        values['lf_cycle_coh'][start:end] = coh[0, local]
        valid['lf_cycle_coh'][start:end] = coherent[0, local]
        for name in _WAVE_NAMES[1:]:
            flag = ('valid_2_4p5k' if name == 'pvr_2_4p5k_db' else
                    'valid_4p5_10k' if name == 'pvr_4p5_10k_db' else 'valid')
            values[name][start:end] = spectrum[name][0, local]
            valid[name][start:end] = spectrum[flag][0, local]
    # 固定名称代表完整频带；不能把低采样率下的残留半带冒充 4.5--10k。
    for name, upper in (('sf_db', 4500), ('pvr_2_4p5k_db', 4500), ('pvr_4p5_10k_db', 10000)):
        if sample_rate / 2 < upper:
            valid[name].zero_()
    return values, valid


def _empty_statistics(names):
    return {side: {group: {name: {'sum': 0., 'count': 0} for name in names}
                   for group in _GROUPS} for side in _SIDES}


def _mean(statistic):
    return statistic['sum'] / statistic['count'] if statistic['count'] else None


def _delta(statistics, side, metric):
    """空组不造 0；同句两端都存在才能定义差值。"""
    soft, loud = (_mean(statistics[side][group][metric]) for group in ('soft', 'loud'))
    return None if soft is None or loud is None else loud - soft


def _views(statistics, names, deltas):
    sides = {side: {group: {name: _mean(statistics[side][group][name]) for name in names}
                    for group in _GROUPS} for side in _SIDES}
    for side in _SIDES:
        sides[side].update({key: _delta(statistics, side, name) for key, name in deltas.items()})
    return {
        'pred': sides['pred'], 'gt': sides['gt'],
        'paired': {'pred': sides['paired_pred'], 'gt': sides['paired_gt']},
        'metric_counts': {side: {group: {name: statistics[side][group][name]['count'] for name in names}
                                 for group in _GROUPS} for side in ('pred', 'gt')},
        'paired_counts': {group: {name: statistics['paired_pred'][group][name]['count'] for name in names}
                          for group in _GROUPS},
    }


def _sample(predicted, target, groups, thresholds, names, deltas, *, rms_source):
    """将真实逐帧数据压成充分统计；每个指标独立保留有效数与配对数。"""
    statistics = _empty_statistics(names)
    for group in _GROUPS:
        for name in names:
            gt_valid = target[1][name] & groups[group] & torch.isfinite(target[0][name])
            pred_valid = (predicted[1][name] & groups[group] & torch.isfinite(predicted[0][name])
                          if predicted is not None else torch.zeros_like(gt_valid))
            both = gt_valid & pred_valid
            for side, data, valid in (('gt', target, gt_valid), ('pred', predicted, pred_valid),
                                      ('paired_gt', target, both), ('paired_pred', predicted, both)):
                if data is not None and valid.any():
                    statistics[side][group][name] = {
                        'sum': float(data[0][name][valid].sum()), 'count': int(valid.sum())}
    return {
        'available': {'pred': predicted is not None, 'gt': True},
        'thresholds': thresholds, 'rms_source': rms_source,
        'counts': {group: int(groups[group].sum()) for group in _GROUPS},
        'statistics': statistics, **_views(statistics, names, deltas),
    }


def _bundle(samples, kind, definitions):
    """帧均值用充分统计合并；耦合差只汇总真正有句内两端的样本。"""
    names, deltas = (_WAVE_NAMES, _WAVE_DELTAS) if kind == 'waveform' else (_STATE_NAMES, _STATE_DELTAS)
    statistics = _empty_statistics(names)
    for side in _SIDES:
        for group in _GROUPS:
            for name in names:
                parts = [sample['statistics'][side][group][name] for sample in samples]
                for part, sample in zip(parts, samples):
                    if (type(part['count']) is not int or not 0 <= part['count'] <= sample['counts'][group]
                            or isinstance(part['sum'], bool) or not isinstance(part['sum'], Real)
                            or not math.isfinite(part['sum']) or (part['count'] == 0 and part['sum'] != 0)):
                        raise ValueError('物理指标充分统计必须是有限 sum 和合法帧 count')
                statistics[side][group][name] = {'sum': math.fsum(part['sum'] for part in parts),
                                               'count': sum(part['count'] for part in parts)}
    views = _views(statistics, names, deltas)
    delta_counts = {}
    for side in _SIDES:
        delta_counts[side] = {}
        destination = views[side] if side in ('pred', 'gt') else views['paired'][side.removeprefix('paired_')]
        for key, name in deltas.items():
            values = [_delta(sample['statistics'], side, name) for sample in samples]
            values = [value for value in values if value is not None]
            destination[key] = math.fsum(values) / len(values) if values else None
            delta_counts[side][key] = len(values)
    result = {
        'schema_version': 3, 'kind': kind, 'definitions': deepcopy(definitions),
        'available': {side: any(sample['available'][side] for sample in samples) for side in ('pred', 'gt')},
        'counts': {'samples': len(samples),
            'pred_available_samples': sum(sample['available']['pred'] for sample in samples),
            'gt_available_samples': sum(sample['available']['gt'] for sample in samples),
            **{group: sum(sample['counts'][group] for sample in samples) for group in _GROUPS}},
        **views, 'delta_counts': delta_counts, 'samples': samples,
    }
    if kind == 'state':
        result.update(waveform_available=False, unavailable_waveform_metrics=[*_WAVE_NAMES, *_WAVE_DELTAS])
    return result


@torch.no_grad()
def waveform_physical_metrics(predicted, target, f0, voiced, frame_mask, *,
                              sample_rate=44100, hop=512, predicted_f0=None, predicted_voiced=None) -> dict:
    """测量浮点 [B,T*hop] 与同形 [B,T] 轨迹；predicted=None 仅统计 GT。

    预测可用时，自己的 F0/voiced 仅用于预测分析；分位组始终来自 GT。未提供
    预测轨迹则采用 GT 条件，不估计新 F0。整句波形必须一次传入，内部块不重算
    分位数；bool 掩码必须明确，NaN padding 不进入 RMS、FFT 或统计。
    """
    _grid(sample_rate, hop)
    mask, truth_voiced = _tensor(frame_mask, 'frame_mask', boolean=True), _tensor(voiced, 'voiced', boolean=True)
    if mask.ndim != 2:
        raise ValueError('frame_mask 必须为 bool [B,T]')
    target, pitch = _tensor(target, 'target'), _tensor(f0, 'f0')
    _same(truth_voiced, mask.shape, 'voiced')
    _same(pitch, mask.shape, 'f0')
    rms, rms_valid = _rms(target, mask, hop)
    prediction = None if predicted is None else _tensor(predicted, 'predicted')
    if prediction is not None:
        _same(prediction, target.shape, 'predicted')
    pred_pitch = pitch if predicted_f0 is None else _tensor(predicted_f0, 'predicted_f0')
    pred_voiced = truth_voiced if predicted_voiced is None else _tensor(predicted_voiced, 'predicted_voiced', boolean=True)
    _same(pred_pitch, mask.shape, 'predicted_f0')
    _same(pred_voiced, mask.shape, 'predicted_voiced')
    samples = []
    for index in range(mask.shape[0]):
        thresholds, groups = _strata(rms[index], rms_valid[index] & truth_voiced[index])
        expected = _wave_frames(target[index], pitch[index], truth_voiced[index], groups['all'], sample_rate, hop)
        actual = (None if prediction is None else _wave_frames(prediction[index], pred_pitch[index],
                  pred_voiced[index], groups['all'], sample_rate, hop))
        samples.append(_sample(actual, expected, groups, thresholds, _WAVE_NAMES, _WAVE_DELTAS,
                               rms_source='target_waveform_hop_rms'))
    return _bundle(samples, 'waveform', _definitions('waveform', sample_rate, hop))


def _batch_integer(batch, key, default):
    """接受 collate 后的整数标量/B 向量，但不接受同批不同音频网格。"""
    value = batch.get(key, default)
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().reshape(-1)
        if not value.numel() or not torch.isfinite(value).all() or not (value == value[0]).all():
            raise ValueError(f'{key} 必须为同批一致的正整数')
        value = value[0].item()
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value) or value <= 0 or int(value) != value:
        raise ValueError(f'{key} 必须为正整数')
    return int(value)


@torch.no_grad()
def state_physical_metrics(output, batch) -> dict:
    """VAR/ACO 可解码状态与同批 GT 对照；不会把状态推算成波形指标。

    output['state'] 或 ['code'] 与 batch['state_target'/'state_weight'] 均须为
    [B,T,32]。逐轴质量只用于可用性（>0），均值单位仍是实际有效帧。GT voiced
    优先使用 batch 独立轨迹；缺失时只能使用有 GT 权重的解码 voiced 轴。
    """
    mask = _tensor(_metric_frame_mask(batch), 'metric_frame_mask', boolean=True)
    target, weight = _tensor(batch['state_target'], 'state_target'), _tensor(batch['state_weight'], 'state_weight')
    _same(target, (*mask.shape, STATE_DIM), 'state_target')
    _same(weight, target.shape, 'state_weight')
    axis_mask = torch.ones_like(target, dtype=torch.bool)
    if 'state_mask' in batch:
        axis_mask = _tensor(batch['state_mask'], 'state_mask', boolean=True)
        _same(axis_mask, target.shape, 'state_mask')
    expected = decode_state(target)
    prediction = output.get('state', output.get('code'))
    actual = None
    if prediction is not None:
        prediction = _tensor(prediction, 'predicted_state')
        _same(prediction, target.shape, 'predicted_state')
        actual = decode_state(prediction)
    if 'voiced' in batch:
        truth_voiced = _tensor(batch['voiced'], 'voiced', boolean=True)
        _same(truth_voiced, mask.shape, 'voiced')
    else:
        index = STATE_INDEX['voiced']
        truth_voiced = (torch.isfinite(expected['voiced']) & (expected['voiced'] >= .5)
                        & (weight[..., index] > 0) & axis_mask[..., index])
    # padding、只读前文、清音以及显式未知轴均先退出，再校验质量权重。
    # 无关区可含 NaN；实际计分轴的非有限/负质量仍应暴露为输入错误。
    scored = mask & truth_voiced
    quality_visible = scored[..., None] & axis_mask
    if not torch.isfinite(weight[quality_visible]).all() or (weight[quality_visible] < 0).any():
        raise ValueError('有效有声轴 state_weight 必须有限且非负')
    supported = (weight > 0) & quality_visible
    if 'waveform' in batch:
        # v3 固定 512；短句余样可能比帧数多，按总长整除会改变每个 hop 的边界。
        hop = _batch_integer(batch, 'hop_size', 512)
        waveform = _tensor(_complete_hops(batch['waveform'], mask, hop), 'waveform')
        rms, rms_valid = _rms(waveform, mask, hop)
        source = 'target_waveform_hop_rms'
    else:
        log_rms = expected['dyn_log_rms'].double()
        rms = log_rms.exp()
        rms_valid = supported[..., STATE_INDEX['dyn_log_rms']] & torch.isfinite(log_rms) & torch.isfinite(rms)
        source = 'decoded_target_dyn_log_rms_cached_40ms'
    samples = []
    for index in range(mask.shape[0]):
        thresholds, groups = _strata(rms[index], mask[index] & truth_voiced[index] & rms_valid[index])
        gt_values = {name: expected[name][index].double() for name in _STATE_NAMES}
        # 未知 GT 轴永远不用于预测对照；两侧仍分别保留自己的非有限有效性。
        valid = {name: supported[index, :, STATE_INDEX[name]] & torch.isfinite(gt_values[name])
                 for name in _STATE_NAMES}
        pred_data = (None if actual is None else
                     ({name: actual[name][index].double() for name in _STATE_NAMES}, valid))
        sample = _sample(pred_data, (gt_values, valid), groups, thresholds, _STATE_NAMES, _STATE_DELTAS, rms_source=source)
        if 'uid' in batch:
            uid = batch['uid'][index]
            if not isinstance(uid, str):
                raise ValueError('uid 必须是逐句字符串列表')
            sample['uid'] = uid
        samples.append(sample)
    return _bundle(samples, 'state', _definitions('state'))


def _aggregate(results, kind):
    """可合并单句、batch 或已聚合结果；只消费保存的逐句充分统计。"""
    samples, definitions = [], None
    for result in results:
        if not isinstance(result, dict) or result.get('kind') != kind or result.get('schema_version') != 3:
            raise ValueError(f'聚合需要 {kind} 指标 JSON 字典列表；waveform/state 请分别聚合')
        current = result.get('definitions')
        if not isinstance(current, dict) or current.get('revision') != 'h3.physical_metrics.v1':
            raise ValueError('物理指标定义或版本缺失')
        if definitions is not None and current != definitions:
            raise ValueError('采样网格或指标定义不同，不能合并物理指标')
        definitions = current
        if not isinstance(result.get('samples'), list):
            raise ValueError('聚合需要 samples 中保存的逐句充分统计')
        samples.extend(deepcopy(result['samples']))
    return _bundle(samples, kind, definitions if definitions is not None else _definitions(kind))


def aggregate_physical_metrics(results: list) -> dict:
    """合并 waveform_physical_metrics 字典列表，允许混有缺失预测的 GT 记录。"""
    return _aggregate(results, 'waveform')


def aggregate_state_physical_metrics(results: list) -> dict:
    """独立合并 state_physical_metrics 字典列表；不产生预测波形数值。"""
    return _aggregate(results, 'state')


def metric_scalars(result: dict) -> dict:
    """只平铺汇总区；键如 pred/soft/lf_cycle_coh，可直接送入 TensorBoard。"""
    scalars = {}

    def visit(value, path):
        if isinstance(value, dict):
            for key, child in value.items():
                visit(child, f'{path}/{key}' if path else str(key))
        elif isinstance(value, Real) and math.isfinite(value):
            scalars[path] = float(value)

    for name in ('pred', 'gt', 'available', 'counts', 'metric_counts', 'paired_counts', 'delta_counts', 'paired'):
        visit(result.get(name), name)
    return scalars
