"""v3乐谱、词典与元音起拍：预测音素时长，不重写原始音符时轴。

辅音安排在元音拍点之前；连续同音、延音和显式休止仍是独立音乐事件。
状态编辑直接调用basics.contract.encode_state，不维护第二份归一化常量。
"""
from __future__ import annotations

from basics.phonemes import resolve_phoneme_key, validate_vocabulary

from dataclasses import dataclass
import math
from typing import Any
import numpy as np
import torch

from basics.config import project_path
from basics.contract import STATE_FIELDS, STATE_NAMES, encode_state
from basics.oral_alias import MOUTH_OPENING_ALIAS_CONTRACT
from deployment.contracts import read_json


@dataclass
class ScorePlan:
    batch: dict[str, torch.Tensor]
    overrides: dict[str, torch.Tensor]
    samples: int
    metadata: dict[str, Any]


def read_dictionary(path):
    """导入项目内UTF-8文本词典：词条后为空格/制表符分隔音素，重复词条拒绝。"""
    result = {}
    for line_number, line in enumerate(project_path(path, output=True).read_text(encoding='utf-8-sig').splitlines(), 1):
        text = line.split('#', 1)[0].strip()
        if not text:
            continue
        values = text.split()
        if len(values) < 2 or values[0] in result:
            raise ValueError(f'词典第{line_number}行缺音素或词条重复')
        result[values[0]] = values[1:]
    return result


def validate_score(score):
    if (not isinstance(score, dict) or type(score.get('schema_version')) is not int
            or score['schema_version'] != 3):
        raise ValueError('乐谱仅接受schema_version=3，旧版本必须显式重新制作')
    allowed = {'schema_version', 'speaker', 'language', 'speaker_strength', 'notes',
               'state', 'dictionary', 'title', 'pre_roll'}
    if set(score) - allowed:
        raise ValueError(f'乐谱未知字段：{sorted(set(score) - allowed)}')
    if any(not isinstance(score.get(name), str) or not score[name] for name in ('speaker', 'language')):
        raise ValueError('speaker和language必须为已发布表内名称')
    if not isinstance(score.get('state', {}), dict):
        raise ValueError('state必须为具名物理编辑字典')
    if not isinstance(score.get('notes'), list) or not score['notes']:
        raise ValueError('乐谱至少需要一个音符')
    return score


def load_score(path):
    return validate_score(read_json(project_path(path, output=True)))


def _number(value, name, *, lower=0., upper=float('inf')):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not lower <= value <= upper:
        raise ValueError(f'{name}必须为[{lower},{upper}]内有限数值')
    return float(value)


def _vowel_index(phones, explicit=None, *, language=None):
    """默认覆盖现有中英日/闽南音素；未知音系要求显式vowel_index，禁止猜拍点。"""
    if explicit is not None:
        if type(explicit) is not int or not 0 <= explicit < len(phones):
            raise ValueError('vowel_index必须为当前音节有效0基音素索引')
        return explicit
    nuclei = {'a', 'e', 'i', 'o', 'u', 'v', 'y', 'aa', 'ae', 'ah', 'ao', 'aw', 'ax',
              'axr', 'ay', 'eh', 'er', 'ey', 'ih', 'ix', 'iy', 'ow', 'oy', 'uh', 'uw',
              'ux', 'ai', 'an', 'ang', 'ao', 'ei', 'en', 'eng', 'er', 'ia', 'ian',
              'iang', 'iao', 'ie', 'in', 'ing', 'iong', 'iu', 'ong', 'ou', 'ua', 'uai',
              'uan', 'uang', 'ue', 'ui', 'un', 'uo', 'vn', 've', 'ɯ', 'ɤ', 'ə', 'ɐ',
              'ɛ', 'ɔ', 'œ', 'ø', 'ɪ', 'ʊ', 'm=', 'n='}
    # 同名音素跨语言并不等价：普通话 y 是声母、v 是韵母，英语 y、v 都是辅音。
    # 只在项目词典已明确用法的语言消歧，保留其他音系的独立元音与显式索引。
    if language in ('zh', 'ja', 'en', 'ko'):
        nuclei.discard('y')
    if language in ('en', 'ko'):
        nuclei.discard('v')
    if language == 'zh':
        nuclei.update(('ir', 'van'))
    elif language == 'ko':
        nuclei.update(('eo', 'eu'))
    elif language == 'nan':
        nuclei.update('ainn ann au aunn enn iann iau iaunn inn io ioo iunn m_v ng_v onn oo uainn uann uinn'.split())
    elif language == 'yue':
        nuclei.update(('aai aak aam aan aang aap aat aau ak am ap at au ek em eoi eon eot ep eu '
                       'ik im ip it oe oek oeng oi ok on ot uk ung ut yu yun yut').split())
    for index, phone in enumerate(phones):
        if phone.lower().rstrip('0123456789:') in nuclei:
            return index
    raise ValueError('无法确定元音拍点，请为该音节显式提供vowel_index（推荐）')



def _mouth_opening_alias(requested):
    """定点规范化别名：不以 0.4 之类数值猜测 signed/unit。

    标量、逐帧列表和 times/values 曲线默认 signed。unit 必须写为
    {'range': 'unit', 'value': ...} 或在曲线字典显式加 range='unit'。
    同时提供别名和规范轴会拒绝，避免字段顺序决定覆盖优先级。
    """
    if 'mouth_opening' not in requested:
        return requested
    result = dict(requested)
    source = result.pop('mouth_opening')
    if source is None:
        return result
    if result.get('jaw_lip_aperture') is not None:
        raise ValueError('mouth_opening 与 jaw_lip_aperture 只能显式编辑其中一个')
    mode = 'signed'
    if isinstance(source, dict):
        source = dict(source)
        mode = source.pop('range', 'signed')
        if set(source) == {'value'}:
            source = source['value']
        elif set(source) != {'times', 'values'}:
            raise ValueError('mouth_opening 需要 value 或 times/values，可显式声明 range')
    if mode not in ('signed', 'unit'):
        raise ValueError('mouth_opening.range 只接受 signed 或 unit（推荐显式 unit）')
    low, high = (-1., 1.) if mode == 'signed' else (0., 1.)

    def convert(value):
        # 混合列表会把 True 静默提升为浮点 1；在 NumPy 转型前明确拒绝。
        if isinstance(value, list) and any(isinstance(item, (bool, np.bool_)) for item in value):
            raise ValueError('mouth_opening 数值列表不能混入布尔值')
        array = np.asarray(value)
        if (array.ndim > 1 or array.dtype.kind not in 'iuf' or not array.size
                or not np.isfinite(array).all() or (array < low).any() or (array > high).any()):
            raise ValueError(f'mouth_opening 的 {mode} 值必须有限且位于 [{low},{high}]')
        converted = 2. * array.astype(np.float64) - 1. if mode == 'unit' else array
        return converted.tolist()

    # 先校验全部源控制点，再调用原曲线插值与状态编码；范围外的未来控制点
    # 也不能因尚未进入当前帧网格而被静默接受。输入字典不会被原地修改。
    result['jaw_lip_aperture'] = ({**source, 'values': convert(source['values'])}
        if isinstance(source, dict) else convert(source))
    return result


def encode_score_overrides(requested, frames, dt, device):
    """物理单位→共享32维编码；未编辑轴mask=0，不把默认值当成真实监督。"""
    requested = _mouth_opening_alias(requested)
    unknown = set(requested) - set(STATE_NAMES)
    if unknown:
        raise ValueError(f'v3不接受这些无定义物理轴：{sorted(unknown)}')
    if {'f0', 'vibrato_cents'} & requested.keys():
        raise ValueError('f0和vibrato_cents为推导量，请编辑base/transition和颤音速率/幅度')
    values, active = {}, torch.zeros(1, frames, len(STATE_FIELDS), device=device)
    for index, field in enumerate(STATE_FIELDS):
        source = requested.get(field.name)
        curve = np.full(frames, field.neutral, np.float32)
        if source is not None:
            if isinstance(source, dict):
                if set(source) != {'times', 'values'}:
                    raise ValueError('物理曲线需要times/values两个字段，时间单位为音频秒')
                times, samples = np.asarray(source['times']), np.asarray(source['values'])
                if (times.ndim != 1 or samples.shape != times.shape or times.size < 1
                        or times.dtype.kind not in 'iuf' or samples.dtype.kind not in 'iuf'
                        or not np.isfinite(times).all() or not np.isfinite(samples).all()
                        or (times < 0).any() or (np.diff(times) <= 0).any()):
                    raise ValueError('物理编辑曲线必须为有限严格递增时钟及等长数值')
                curve = np.interp(np.arange(frames) * dt, times, samples).astype(np.float32)
            elif isinstance(source, list):
                array = np.asarray(source)
                if array.shape != (frames,) or array.dtype.kind not in 'iuf':
                    raise ValueError('逐帧物理编辑需要与实际frames相同长度的数值列表')
                curve = array.astype(np.float32)
            else:
                curve[:] = _number(source, field.name, lower=field.lower, upper=field.upper)
            if not np.isfinite(curve).all() or (curve < field.lower).any() or (curve > field.upper).any():
                raise ValueError(f'{field.name}物理编辑越过声明范围')
            active[..., index] = 1.
        values[field.name] = torch.from_numpy(curve).unsqueeze(0).to(device)
    onset = ['onset_' + name for name in ('balanced', 'breathy', 'glottal')]
    selected = [name for name in onset if requested.get(name) is not None]
    if selected and (len(selected) != 3 or not torch.allclose(sum(values[name] for name in onset),
                                                            torch.ones(1, frames, device=device), atol=1e-5)):
        raise ValueError('三态起音权重请同时提供并逐帧和为1，不做隐式归一化')
    return {'state': encode_state(values), 'state_mask': active}


def plan_score(score, model, config, vocabulary, speakers, languages, device=None, *, global_phonemes=None):
    """构造完整可推理乐谱。首字辅音无前置时间时显式记录自动pre_roll。"""
    validate_score(score)
    device = torch.device('cpu') if device is None else torch.device(device)
    speaker, language = score['speaker'], score['language']
    if speaker not in speakers or language not in languages:
        raise ValueError('未知歌手/语言；请使用声库已声明的名称')
    strength = _number(score.get('speaker_strength', 1.), 'speaker_strength', upper=1.)
    dictionary = read_dictionary(score['dictionary']) if 'dictionary' in score else {}
    phones, token_midi, token_rest, groups, events = [], [], [], [], []
    elapsed = 0.
    for serial, note in enumerate(score['notes']):
        if (not isinstance(note, dict) or set(note) - {'midi', 'duration', 'phonemes', 'lyric',
                'phone_durations', 'consonant_lead', 'vowel_index', 'tie'}):
            raise ValueError(f'第{serial+1}个音符字段无效')
        duration = _number(note.get('duration'), 'duration', lower=1e-8)
        rest = note.get('midi') is None
        midi = 0. if rest else _number(note['midi'], 'midi', upper=127.)
        tie = note.get('tie', False)
        if type(tie) is not bool:
            raise ValueError('tie必须为布尔值')
        if tie:
            if rest or not groups or groups[-1]['rest'] or set(note) - {'midi', 'duration', 'tie'}:
                raise ValueError('延音必须延续前一有声音节，不得重新发辅音')
            groups[-1]['end'] += duration
        else:
            sequence = note.get('phonemes')
            if 'lyric' in note:
                if sequence is not None or rest or not isinstance(note['lyric'], str):
                    raise ValueError('lyric与phonemes二选一，休止不接受歌词')
                sequence = dictionary.get(note['lyric'])
                if sequence is None:
                    raise ValueError(f'词典无词条：{note["lyric"]!r}，推荐显式phonemes')
            if sequence is None and rest:
                sequence = ['SP']
            if (not isinstance(sequence, list) or not sequence
                    or any(not isinstance(p, str) or not p or p.strip() != p for p in sequence)):
                raise ValueError('有声音符需要phonemes或可查词典的lyric')
            # 无音高的换气与静音是训练中两个独立的全局音素。休止默认仍是
            # SP，只有谱面显式写出 AP 才生成换气，禁止把任意歌词塞进休止。
            if rest and sequence not in (['SP'], ['AP']):
                raise ValueError('休止音素仅接受单个 SP（静音）或 AP（换气）')
            nucleus = 0 if rest else _vowel_index(sequence, note.get('vowel_index'), language=language)
            indices = list(range(len(phones), len(phones) + len(sequence)))
            groups.append({'start': elapsed, 'end': elapsed + duration, 'indices': indices,
                           'nucleus': nucleus, 'rest': rest, 'note': note})
            phones.extend(sequence)
            token_midi.extend([midi] * len(sequence))
            token_rest.extend([rest] * len(sequence))
        events.append({'start': elapsed, 'end': elapsed + duration, 'midi': midi, 'rest': rest})
        elapsed += duration
    if elapsed > float(config.data['max_phrase_seconds']):
        raise ValueError('超过声库单乐句长度限制，请按实际休止拆分，不能静默截断')
    # 全局 AP/SP 及显式声明的扩展全局音素不加语言前缀；普通音素仍保留语言键。
    # 元数据由原生检查点或 ONNX 包传入，不能按无冒号键猜测或降级查表。
    globals_ = ('AP', 'SP') if global_phonemes is None else global_phonemes
    vocabulary = validate_vocabulary(vocabulary, global_phonemes=globals_)
    keys = [resolve_phoneme_key(language, phone, globals_) for phone in phones]
    unknown = sorted(set(keys) - vocabulary.keys())
    if unknown:
        raise ValueError(f'词表无音素，拒绝UNK替换：{unknown}')
    tokens = torch.tensor([[vocabulary[key] for key in keys]], device=device, dtype=torch.int64)
    speaker_id = torch.tensor([speakers[speaker]], device=device)
    language_id = torch.tensor([languages[language]], device=device)
    token_note_midi = torch.tensor([token_midi], device=device, dtype=torch.float32)
    token_note_rest = torch.tensor([token_rest], device=device, dtype=torch.bool)
    # 先合并延音，再将同一字词的总秒数和起音 MIDI 广播给组内音素。
    # 显式 phone_durations 和预测布局均发生在此后，不能反向污染谱面条件。
    duration_score = torch.tensor([[
        [i == group['indices'][0], i == group['indices'][-1], group['end'] - group['start'],
         token_midi[i], token_rest[i]]
        for group in groups for i in group['indices']]], device=device, dtype=torch.float32)
    speaker_strength = torch.tensor([strength], device=device)
    with torch.inference_mode():
        predicted = model.predict_durations(tokens, speaker_id, language_id,
            token_note_midi, token_note_rest, speaker_strength=speaker_strength,
            duration_score=duration_score)[0].float().cpu().numpy()
    if predicted.shape != (len(phones),) or not np.isfinite(predicted).all() or (predicted <= 0).any():
        raise ValueError('时长模型输出形状/数值无效')
    # 先确定辅音前置时间，再统一移动时间原点；音符之间的音乐间距保持原值。
    frame_seconds = config.audio['hop_size'] / config.audio['sample_rate']
    for group_index, group in enumerate(groups):
        note, nucleus, indices = group['note'], group['nucleus'], group['indices']
        weights = predicted[indices].astype(np.float64)
        explicit = note.get('phone_durations')
        if explicit is not None:
            weights = np.asarray(explicit)
            if weights.shape != (len(indices),) or weights.dtype.kind not in 'iuf' or not np.isfinite(weights).all() or (weights < 0).any():
                raise ValueError('phone_durations必须为等长、非负有限秒数')
            if abs(float(weights[nucleus:].sum()) - (group['end'] - group['start'])) > 1e-5:
                raise ValueError('元音及其后音素的phone_durations之和必须等于完整音节时长；前置辅音单列')
        if nucleus:
            if explicit is not None:
                lead = float(weights[:nucleus].sum())
            elif language == 'zh' and nucleus == 1 and len(indices) == 2:
                # 普通话一声一韵：时长头已经给出帧数。再按当前音符长度缩放，
                # 会让同一个字头随延音变长，且把短音上的清辅音截掉。
                lead = min(.5, float(weights[0]) * frame_seconds)
                if group_index:
                    # 只借前一组末音素的可用时间，给它保留一帧；极短时双方平分。
                    prev = groups[group_index - 1]
                    tail = prev['weights'][prev['nucleus']:]
                    span = (prev['end'] - prev['start']) * float(tail[-1] / tail.sum())
                    lead = min(lead, span - min(frame_seconds, span * .5))
            else:
                lead = min(.15, float(weights[:nucleus].sum()/weights.sum()) * (group['end']-group['start']))
            if 'consonant_lead' in note:
                requested_lead = _number(note['consonant_lead'], 'consonant_lead', upper=.5)
                if explicit is not None and abs(requested_lead-lead) > 1e-5:
                    raise ValueError('consonant_lead与显式辅音时长矛盾')
                lead = requested_lead
        else:
            lead = 0.
            if note.get('consonant_lead', 0.) != 0.:
                raise ValueError('无前置辅音的音节不能设置consonant_lead')
        if weights[nucleus:].sum() <= 0 or nucleus and weights[:nucleus].sum() <= 0:
            raise ValueError('元音或前置辅音缺少有效时长权重')
        group.update(weights=weights, lead=lead)
    needed = max(0., max(group['lead']-group['start'] for group in groups))
    pre_roll = _number(score.get('pre_roll', needed), 'pre_roll')
    if pre_roll + 1e-7 < needed:
        raise ValueError('pre_roll不足以容纳首字辅音；推荐省略以自动计算或增加前导休止')
    if elapsed+pre_roll > float(config.data['max_phrase_seconds'])+1e-6:
        raise ValueError('完整音频含pre_roll超过单乐句长度限制，请按实际休止拆分')
    for event in events:
        event['start'] += pre_roll
        event['end'] += pre_roll
    intervals = []
    for group in groups:
        start, end = group['start']+pre_roll, group['end']+pre_roll
        split, weights, lead = group['nucleus'], group['weights'], group['lead']
        boundaries = [start-lead]
        if split:
            boundaries += list(start-lead + np.cumsum(weights[:split]/weights[:split].sum())*lead)
        boundaries += list(start + np.cumsum(weights[split:]/weights[split:].sum())*(end-start))
        boundaries[-1] = end
        for index, left, right in zip(group['indices'], boundaries[:-1], boundaries[1:], strict=True):
            intervals.append({'index': index, 'start': float(left), 'end': float(right)})
    # 下一字辅音可能占用前字尾音/休止，只截前一音素的实际边界，不移动元音拍点。
    for index in range(len(intervals)-1):
        intervals[index]['end'] = min(intervals[index]['end'], intervals[index+1]['start'])
        if intervals[index]['end'] < intervals[index]['start'] - 1e-7:
            raise ValueError('辅音前置跨越完整前一音素，请缩短consonant_lead（推荐）')
    rate, hop = config.audio['sample_rate'], config.audio['hop_size']
    samples = round((elapsed+pre_roll) * rate)
    frames = math.ceil(samples/hop)
    if frames < 1:
        raise ValueError('乐谱没有可生成采样')
    times = np.arange(frames) * hop/rate
    mapping, midi = np.zeros(frames, np.int64), np.zeros(frames, np.float32)
    rest, phase, duration, phone_phase = np.ones(frames, bool), np.zeros(frames,np.float32), np.zeros(frames,np.float32), np.zeros(frames,np.float32)
    durations = np.zeros(len(phones), np.int64)
    for interval in intervals:
        active = (times >= interval['start']-1e-9) & (times < interval['end']-1e-9)
        mapping[active] = interval['index']+1
        durations[interval['index']] += int(active.sum())
        # 边界容差选帧在浮点误差下可能略微超出 [0, 1]，统一夹紧防止触发校验异常。
        phone_phase[active] = np.clip((times[active]-interval['start'])/max(1e-12, interval['end']-interval['start']), 0.0, 1.0)
    if (mapping == 0).any():
        # 显式多余pre_roll是静音，需要实际SP词条；不能用第一个辅音伪装padding。
        key = resolve_phoneme_key(language, 'SP', globals_)
        gap_seconds = intervals[0]['start']
        gap = mapping == 0
        if not np.array_equal(gap, times < gap_seconds - 1e-9) or key not in vocabulary:
            raise ValueError('音素时轴有未覆盖区间或缺少前导SP词条')
        # 1 基映射中原来的 0 正好变成首个 SP，所有原音素依时间顺序整体右移。
        # 帧计数只用于离散对齐；谱面时长和相位使用真实秒数，不能向上取整到 hop。
        mapping += 1
        phone_phase[gap] = times[gap] / gap_seconds
        events.insert(0, dict(start=0., end=gap_seconds, midi=0., rest=True))
        tokens = torch.cat((tokens.new_tensor([[vocabulary[key]]]), tokens), 1)
        token_note_midi = torch.cat((token_note_midi.new_zeros(1, 1), token_note_midi), 1)
        token_note_rest = torch.cat((token_note_rest.new_ones(1, 1), token_note_rest), 1)
        gap_score = duration_score.new_tensor([[[1., 1., gap_seconds, 0., 1.]]])
        duration_score = torch.cat((gap_score, duration_score), 1)
        durations = np.insert(durations, 0, gap.sum())
        phones.insert(0, 'SP')
    for event in events:
        active = (times >= event['start']-1e-9) & (times < event['end']-1e-9)
        midi[active], rest[active], duration[active] = event['midi'], event['rest'], event['end']-event['start']
        phase[active] = np.clip((times[active]-event['start'])/(event['end']-event['start']), 0.0, 1.0)
    arrays = {'mel2ph': mapping, 'note_midi': midi, 'note_rest': rest, 'note_phase': phase,
              'phone_phase': phone_phase, 'note_duration': duration, 'frame_mask': np.ones(frames,bool),
              'token_durations': durations, 'token_mask': np.ones(len(phones),bool)}
    batch = {name: torch.from_numpy(array).unsqueeze(0).to(device) for name,array in arrays.items()}
    batch.update(tokens=tokens, speaker_id=speaker_id, language_id=language_id,
                 speaker_strength=speaker_strength, duration_score=duration_score,
                 token_note_midi=token_note_midi, token_note_rest=token_note_rest)
    overrides = encode_score_overrides(score.get('state',{}), frames, hop/rate, device)
    return ScorePlan(batch,overrides,samples,{'duration_seconds': elapsed+pre_roll,
        'score_duration_seconds': elapsed, 'pre_roll_seconds':pre_roll,'frames':frames,
        'phonemes':phones,'time_origin':'frame_start','vowel_anchor':True,
        'zero_frame_tokens':np.flatnonzero(durations==0).tolist(),
        'vowel_beats_seconds':[group['start']+pre_roll for group in groups if not group['rest']],
        'physical_edits':score.get('state',{}),'speaker_strength':strength})
