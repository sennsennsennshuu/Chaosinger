"""ACO身份训练的同内容时长形变；不改前端、缓存、身份或原batch。

仅供关闭waveform/velocity_terminal/flow_texture/独立endpoint损失的rev2
adapter使用，调用方配置负责守卫。波形永远不伪造变速监督。所有随机数来自
独立CPU Generator；总有效帧数、句数及token出现顺序严格不变。
"""
from __future__ import annotations

import math
import statistics
from typing import Any

import torch


_UNCHANGED = frozenset({'tokens', 'token_mask', 'token_durations', 'token_note_midi',
    'token_note_rest', 'waveform', 'noise', 'flow_noise', 'acoustic_noise',
    'speaker_embedding', 'language_embedding', 'identity', 'frame_mask'})
_F0_VOICE = {'f0':'voiced', 'condition_f0':'condition_voiced', 'cached_f0':'cached_voiced'}


def _allocate(weights, lower, upper, total):
    """有界比例分配加最大余数取整，满足整数上下限及精确总和。"""
    if not sum(lower) <= total <= sum(upper):
        raise ValueError('时长整数分配上下限不包含原总帧数')
    low, high = 0., 1.
    while sum(min(hi, max(lo, weight * high)) for weight, lo, hi in zip(weights, lower, upper)) < total:
        high *= 2
    for _ in range(64):
        middle = (low + high) / 2
        value = sum(min(hi, max(lo, weight * middle)) for weight, lo, hi in zip(weights, lower, upper))
        if value < total: low = middle
        else: high = middle
    quotas = [min(hi, max(lo, weight * high)) for weight, lo, hi in zip(weights, lower, upper)]
    result = [max(lo, min(hi, int(math.floor(value)))) for value, lo, hi in zip(quotas, lower, upper)]
    remainder = total - sum(result)
    order = sorted(range(len(result)), key=lambda i: (-(quotas[i] - result[i]), i))
    for i in order:
        if remainder and result[i] < upper[i]: result[i] += 1; remainder -= 1
    if remainder: raise RuntimeError('时长整数分配未闭合')
    return result


def _plan(batch, index, generator):
    """只读CPU几何规划；无法证明note时钟的句子明确跳过。"""
    mask = batch['frame_mask'][index]
    valid = mask.nonzero().flatten().tolist(); count = len(valid)
    if not count: return None, 'empty_frame_mask'
    if valid != list(range(valid[0], valid[-1] + 1)): return None, 'noncontiguous_frame_mask'
    mapping = batch['mel2ph'][index].long()
    if bool((mapping[~mask] != 0).any()): return None, 'phone_frames_outside_valid_mask'
    token_mask = batch['token_mask'][index]
    token_count = int(token_mask.sum())
    if count < token_count: return None, 'fewer_frames_than_valid_phones'
    original = mapping[valid].tolist(); phones=[]; spans=[]
    for position, phone in enumerate(original):
        if phone < 1 or phone > token_mask.numel() or not bool(token_mask[phone - 1]):
            raise ValueError('有效mel2ph必须指向原有效token')
        if not phones or phone != phones[-1]: phones.append(phone); spans.append([position, position + 1])
        else: spans[-1][1] += 1
    if phones != sorted(set(phones)): return None, 'nonmonotonic_phone_occurrences'
    if len(phones) != token_count: return None, 'zero_frame_valid_phone'
    if count <= 1: return None, 'single_frame_sentence'
    midi = batch['note_midi'][index, valid].double().tolist()
    rest = batch['note_rest'][index, valid].bool().tolist()
    phase = batch['note_phase'][index, valid].double().tolist()
    duration = batch['note_duration'][index, valid].double().tolist()
    if any(not math.isfinite(x) for values in (midi, phase, duration) for x in values):
        raise ValueError('note几何包含非有限数')
    notes=[];note_ids=[];clock=[];zero_repeats=[]
    for i in range(count):
        if not 0 <= phase[i] <= 1 or duration[i] <= 0: return None, 'invalid_note_geometry'
        reset = i == 0 or midi[i] != midi[i-1] or rest[i] != rest[i-1] or phase[i] < phase[i-1]
        # 相邻同MIDI单帧音符可以都从0开始；其它相位停滞没有足够事件证据。
        if i and not reset and phase[i] == phase[i-1]:
            if phase[i] == 0:
                reset = True;zero_repeats.append(i)
            else: return None, 'ambiguous_note_phase'
        if reset: notes.append([i, i + 1, phase[i], duration[i]])
        else:
            if not math.isclose(duration[i], notes[-1][3], rel_tol=1e-6, abs_tol=1e-7):
                return None, 'note_duration_changes_without_event'
            notes[-1][1] = i + 1
            clock.append((phase[i] - phase[i-1]) * duration[i])
        note_ids.append(len(notes) - 1)
    if not clock: return None, 'ambiguous_note_clock'
    dt = statistics.median(clock)
    if dt <= 0 or any(not math.isclose(value, dt, rel_tol=2e-4, abs_tol=1e-7) for value in clock):
        return None, 'inconsistent_note_clock'
    # 相邻零相位只有在原duration证实两个单帧note时才可解释为重复事件。
    # 否则它也可能是缺失/量化后的相位平台，不能凭空拆成多个音符。
    if any(not math.isclose(duration[j],dt,rel_tol=2e-4,abs_tol=1e-7)
           for i in zero_repeats for j in (i-1,i)):
        return None, 'ambiguous_zero_phase_plateau'
    cells=[];cell_counts=[]
    for start, stop in spans:
        phone_cells=[];cursor=start
        while cursor < stop:
            end=cursor+1
            while end < stop and note_ids[end] == note_ids[cursor]: end += 1
            phone_cells.append((cursor, end, note_ids[cursor]));cursor=end
        cells.append(phone_cells);cell_counts.append(len(phone_cells))
    old = [stop - start for start, stop in spans]
    ratios = (.65 + .85 * torch.rand(len(phones), generator=generator, device='cpu', dtype=torch.float64)).tolist()
    lower = [max(c, int(math.ceil(.65 * length))) for c, length in zip(cell_counts, old)]
    upper = [int(math.floor(1.5 * length)) for length in old]
    new = _allocate([length * ratio for length, ratio in zip(old, ratios)], lower, upper, count)
    if new == old: return None, 'integer_duration_unchanged'
    positions=[];new_map=[];new_notes=[];phone_phase=[]
    for phone, phone_cells, length in zip(phones, cells, new):
        cell_old=[stop-start for start,stop,_ in phone_cells]
        lengths=_allocate(cell_old,[1]*len(cell_old),[length]*len(cell_old),length)
        for (start, stop, note), size in zip(phone_cells, lengths):
            # 中心重采样严格限制在同phone×note交集，不跨过短音符或相邻phone。
            positions.extend(valid[0]+min(stop-1,max(start,start+(j+.5)*(stop-start)/size-.5)) for j in range(size))
            new_map.extend([phone]*size);new_notes.extend([note]*size)
        phone_phase.extend(j/length for j in range(length))
    new_note_phase=[];new_note_duration=[];note_details=[]
    for note, (start, stop, first_phase, old_duration) in enumerate(notes):
        new_count=new_notes.count(note)
        if not new_count: return None, 'note_occurrence_lost'
        # 原note边界和帧量化并不严格闭合；明确采用离散帧中心时钟。
        # 这不是保留原连续起止分数：新事件每帧恰好dt，不继承首相位偏移。
        new_duration=new_count*dt
        values=[(j+.5)/new_count for j in range(new_count)]
        new_note_phase.extend(values)
        new_note_duration.extend([new_duration]*new_count)
        note_details.append({'old_frames':stop-start,'new_frames':new_count,'old_duration':old_duration,'new_duration':new_duration,
                             'source_first_phase':first_phase,'source_last_phase':phase[stop-1]})
    if len(positions)!=count or any(b<a for a,b in zip(positions,positions[1:])):
        raise RuntimeError('形变source positions必须单调且保持有效帧总数')
    return {'valid':valid,'positions':positions,'mel2ph':new_map,'phone_phase':phone_phase,
            'note_phase':new_note_phase,'note_duration':new_note_duration,
            'details':{'phones':phones,'old_phone_frames':old,'new_phone_frames':new,'sampled_ratios':ratios,
                       'note_occurrences':note_details,'dt_seconds':dt,
                       'note_clock':'discrete_frame_centres_v1'}}, None


def _sample(value, index, positions, *, nearest=False, support=None):
    """可微插值；F0正频率/有声支持归一化，不让清音0压低有声音高。"""
    position=torch.tensor(positions,device=value.device,dtype=torch.float64)
    low=position.floor().long();high=(low+1).clamp_max(value.shape[1]-1)
    closest=(position+.5).floor().long()
    source=value[index]
    if nearest or not value.is_floating_point(): return source.index_select(0,closest)
    dtype=torch.float64 if value.dtype==torch.float64 else torch.float32
    weight=(position-low).to(dtype).reshape(-1,*([1]*(value.ndim-2)))
    a=source.index_select(0,low).to(dtype);b=source.index_select(0,high).to(dtype)
    if support is None: result=a*(1-weight)+b*weight
    else:
        valid=support[index].to(device=value.device)
        left=valid.index_select(0,low).to(dtype);right=valid.index_select(0,high).to(dtype)
        total=left*(1-weight)+right*weight
        numerator=a*left*(1-weight)+b*right*weight
        result=torch.where(valid.index_select(0,closest)&(total>0),numerator/total.clamp_min(torch.finfo(dtype).eps),0.)
    return result.to(value.dtype)


def augment_identity_timing(batch: dict[str, Any], *, probability: float,
                            seed: int) -> tuple[dict[str, Any], dict[str, Any]]:
    """逐句Bernoulli、每phone 0.65..1.5倍，整数闭合后严格保持总有效帧。

    p0原对象返回且不建Generator。p>0只复制实际发生形变的帧张量及
    token_durations；token序列、UID、身份、长度/曝光和原waveform引用不改。
    note MIDI/rest及所有mask最近邻；phone phase重建，note事件按原reset
    保序保留；duration=新事件帧数*已验dt，phase=(j+.5)/新事件帧数。
    该规则明确离散化note边界，不声称保留原连续起止分数。
    cached_f0_continuous保留其自身正频率支持（不因硬UV而抹掉连续轨）。
    condition_features保留教师混合坐标，按相同source positions连续重采样。
    无法证明几何的句子跳过并给出原因，不补假phone或假note。
    """
    if type(probability) not in (int,float) or not math.isfinite(probability) or not 0<=probability<=1:
        raise ValueError('时长增强probability必须为[0,1]有限数值')
    stats={'augmented_sentences':0,'selected_sentences':0,'skipped_by_reason':{},'sentences':[]}
    if probability==0: return batch,stats
    if type(seed) is not int or not 0<=seed<2**63: raise ValueError('时长增强seed必须是合法非负整数')
    mask=batch.get('frame_mask');mapping=batch.get('mel2ph');tokens=batch.get('tokens')
    if (not isinstance(mask,torch.Tensor) or mask.ndim!=2 or mask.dtype!=torch.bool
            or not isinstance(mapping,torch.Tensor) or mapping.shape!=mask.shape or mapping.dtype!=torch.long
            or not isinstance(tokens,torch.Tensor) or tokens.ndim!=2 or tokens.shape[0]!=mask.shape[0]):
        raise ValueError('时长增强需要bool[B,T] mask、int64[B,T] mel2ph及[B,N] tokens')
    for name in ('note_midi','note_rest','note_phase','note_duration'):
        if name not in batch or batch[name].shape!=mask.shape: raise ValueError('缺少同帧轴note字段：'+name)
    generator=torch.Generator(device='cpu').manual_seed(seed)
    chosen=torch.rand(mask.shape[0],generator=generator,device='cpu')<probability
    stats['selected_sentences']=int(chosen.sum())
    # 只按整批复制七个几何字段，避免GPU上逐句多次同步；主数据仍留原设备。
    # 无句子被选中时无需复制，辅助生成器也不触碰Torch主随机流。
    if not bool(chosen.any()): return batch,stats
    geometry_names=('frame_mask','mel2ph','note_midi','note_rest','note_phase','note_duration')
    cpu_geometry={name:batch[name].detach().cpu() for name in geometry_names}
    token_mask=batch.get('token_mask')
    cpu_geometry['token_mask']=(token_mask.detach().cpu() if token_mask is not None
                                else tokens.detach().cpu()!=0)
    plans=[]
    for index in chosen.nonzero().flatten().tolist():
        plan,reason=_plan(cpu_geometry,index,generator)
        if reason: stats['skipped_by_reason'][reason]=stats['skipped_by_reason'].get(reason,0)+1
        else: plans.append((index,plan))
    if not plans: return batch,stats
    fields={name:value for name,value in batch.items() if isinstance(value,torch.Tensor)
            and value.ndim>=2 and tuple(value.shape[:2])==tuple(mask.shape)
            and name not in _UNCHANGED and not name.startswith('token_')}
    result=dict(batch)
    for name,value in fields.items(): result[name]=value.clone()
    if 'token_durations' in batch: result['token_durations']=batch['token_durations'].clone()
    for index,plan in plans:
        valid=plan['valid'];positions=plan['positions']
        for name,value in fields.items():
            nearest=value.dtype==torch.bool or not value.is_floating_point() or 'mask' in name or name in ('note_midi','note_rest')
            support=None
            if name in _F0_VOICE:
                voice_name=_F0_VOICE[name]
                if voice_name not in batch: raise ValueError('F0缺少对应清浊：'+name)
                support=batch[voice_name].bool()&(value>0)
            elif name.endswith('f0_continuous'): support=value>0
            sampled=_sample(value,index,positions,nearest=nearest,support=support)
            result[name][index]=torch.zeros_like(value[index])
            result[name][index,valid]=sampled
        for name in ('mel2ph','phone_phase','note_phase','note_duration'):
            if name in result:
                result[name][index,valid]=result[name].new_tensor(plan[name])
        if 'token_durations' in result:
            durations=torch.bincount(result['mel2ph'][index].long(),minlength=tokens.shape[1]+1)[1:]
            result['token_durations'][index]=durations.to(result['token_durations'])
        stats['sentences'].append({'batch_index':index,'valid_frames_before':len(valid),
                                  'valid_frames_after':len(valid),**plan['details']})
    stats['augmented_sentences']=len(plans)
    return result,stats
