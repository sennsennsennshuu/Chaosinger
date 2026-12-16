"""G.2/G.4 的只读前窗拼接、监督掩码与纯函数随机计划。

有效帧和监督帧是两个独立概念：前窗仍进入所有注意力和积分层，只在
损失入口被排除。样本不持有随机游标，因此多进程预取不会消费训练状态。
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
import random

import torch

from basics.contract import STATE_DIM, STATE_INDEX
from utils.checkpoint import stable_hash


TOKEN_FIELDS = frozenset(('tokens', 'token_durations', 'token_mask',
                          'loss_token_mask', 'token_note_midi', 'token_note_rest', 'duration_score'))


def loss_frame_mask(batch):
    """合并可见时轴与只读监督边界；不能把此结果用于 attention/ODE。"""
    frame = batch['frame_mask']
    loss = batch.get('loss_frame_mask', frame)
    if (loss.shape != frame.shape or loss.dtype != torch.bool
            or loss.device != frame.device or frame.dtype != torch.bool):
        raise ValueError('loss_frame_mask 必须与 frame_mask 同设备同形 bool')
    return frame & loss


def loss_token_mask(batch):
    """时长只监督目标句真实音素，零帧音素沿用原 token_mask。"""
    valid = batch['tokens'] != 0
    for name in ('token_mask', 'loss_token_mask'):
        mask = batch.get(name, valid)
        if mask.shape != valid.shape or mask.dtype != torch.bool or mask.device != valid.device:
            raise ValueError(f'{name} 必须与 tokens 同设备同形 bool')
        valid = valid & mask
    return valid


@dataclass(frozen=True)
class ContextSettings:
    """冻结配置副本，DataLoader worker 无需共享可变 Config 或 RNG。"""
    seed: int
    sample_rate: int
    hop_size: int
    prob_zero: float = .25
    min_seconds: float = .5
    max_seconds: float = 4.
    neighbor_prob: float = .70
    neighbor_min_seconds: float = 2.
    sp_min_seconds: float = .15
    sp_max_seconds: float = .30

    @classmethod
    def from_config(cls, config):
        t = config.training
        result = cls(t.seed, config.audio['sample_rate'], config.audio['hop_size'],
            **{name: getattr(t, 'context_' + name, field.default)
               for name, field in cls.__dataclass_fields__.items()
               if name not in ('seed', 'sample_rate', 'hop_size')})
        if (type(result.seed) is not int or result.seed < 0
                or type(result.sample_rate) is not int or result.sample_rate < 1
                or type(result.hop_size) is not int or result.hop_size < 1):
            raise ValueError('context 的 seed/sr/hop 必须为合法整数')
        values = (result.prob_zero, result.neighbor_prob, result.neighbor_min_seconds, result.min_seconds,
                  result.max_seconds, result.sp_min_seconds, result.sp_max_seconds)
        if any(type(value) not in (int, float) or not math.isfinite(value) for value in values):
            raise ValueError('context 参数必须为有限数值')
        if (not 0. <= result.prob_zero <= 1. or not 0. <= result.neighbor_prob <= 1.
                or not 0. < result.min_seconds <= result.neighbor_min_seconds <= result.max_seconds <= 4.
                or not .15 <= result.sp_min_seconds <= result.sp_max_seconds <= .30):
            raise ValueError('context 概率、0~4s 前窗或 0.15~0.30s SP 边界无效')
        return result

    @property
    def max_prefix_frames(self):
        """分别向上取整，覆盖随机 round 与邻句分支的最坏帧数。"""
        if self.prob_zero == 1.:
            return 0
        scale = self.sample_rate / self.hop_size
        return math.ceil(self.max_seconds * scale) + math.ceil(self.sp_max_seconds * scale)

    def generator(self, epoch, index):
        """不使用进程 hash 或全局 RNG，跨 worker/进程/恢复保持同一计划。"""
        if type(epoch) is not int or epoch < 0 or type(index) is not int or index < 0:
            raise ValueError('context epoch/index 必须为非负整数')
        return random.Random(int(stable_hash(('v3.context', self.seed, epoch, index))[:16], 16))

    def identity(self):
        return asdict(self)


def readonly_target(item):
    """即使无前窗也显式输出监督掩码，保持整批字段一致。"""
    result = dict(item)
    result['loss_frame_mask'] = item['frame_mask'].clone()
    result['loss_token_mask'] = item.get('token_mask', item['tokens'] != 0).clone() & item['tokens'].ne(0)
    result['context_frames'] = item['tokens'].new_zeros(())
    return result


def tail_context(item, frames, *, hop_size):
    """截取尾部实际帧并重新建立 1 基 mel2ph，原局部相位绝不重算。

    仅保留截窗引用的音素，截断的前文 token_durations 改为实际可见帧数。
    这不会影响目标句的时长监督，也不会把整条前句音素偷带入帧预算。
    """
    if type(frames) is not int or frames < 1 or hop_size < 1:
        raise ValueError('前窗帧数与 hop_size 必须为正整数')
    total = item['frame_mask'].shape[0]
    # 丢弃缓存尾部 padding；内部孔洞仍保留，交给原有效性掩码处理。
    valid = torch.nonzero(item['frame_mask'], as_tuple=False)
    if not len(valid):
        raise ValueError('前句没有任何有效上下文帧')
    end = int(valid[-1, 0]) + 1
    start = max(0, end - frames)
    mapping = item['mel2ph'][start:end]
    used = torch.unique(mapping[mapping > 0], sorted=True)
    if not len(used):
        raise ValueError('前窗缺少可映射的真实音素')
    remap = mapping.new_zeros(item['tokens'].shape[0] + 1)
    remap[used] = torch.arange(1, len(used) + 1, device=mapping.device)
    result = {}
    for name, value in item.items():
        if not isinstance(value, torch.Tensor) or value.ndim == 0:
            result[name] = value
        elif name in TOKEN_FIELDS:
            result[name] = value[used - 1].clone()
        elif name == 'waveform':
            if value.shape[0] < end * hop_size:
                raise ValueError('前句 waveform 不足以覆盖帧网格')
            result[name] = value[start * hop_size:end * hop_size].clone()
        elif value.shape[0] == total:
            result[name] = value[start:end].clone()
        else:
            raise ValueError(f'未知的前窗时轴字段：{name}')
    result['mel2ph'] = remap[mapping]
    if 'token_durations' in result:
        result['token_durations'] = torch.bincount(result['mel2ph'], minlength=len(used) + 1)[1:].to(
            item['token_durations'].dtype)
    return result


def _silence_state(reference, frames):
    """合法静音编码：零 Hz/清音和绝对能量下界，其余无声轴为编码零。"""
    state = reference.new_zeros((frames, STATE_DIM))
    state[:, STATE_INDEX['f0']] = -1.
    state[:, STATE_INDEX['voiced']] = -1.
    state[:, 10:18] = -1.
    state[:, STATE_INDEX['dyn_log_rms']] = -1.
    return state


def prepend_context(target, previous, *, frames, sp_frames, sp_token_id, hop_size, sample_rate):
    """拼成 [前句尾部, SP, 目标句]，只移动索引，不改变目标句任何局部坐标。

    输入均为未 batch 的 Tensor 字典。context_frames 包含 SP；waveform 使用
    同一个前缀帧偏移，损失与推理输出据此裁除，避免音频和标签错位一帧。
    """
    if (type(sp_frames) is not int or sp_frames < 0 or type(sp_token_id) is not int
            or sp_token_id < 1):
        raise ValueError('SP 必须是全局非 padding ID，间隔帧数不能为负')
    for name in ('speaker_id', 'language_id'):
        if name not in previous or name not in target:
            raise ValueError(f'前窗缺少 {name}')
    if not torch.equal(previous['speaker_id'], target['speaker_id']):
        raise ValueError('禁止跨歌手拼接只读前窗')
    if not torch.equal(previous['language_id'], target['language_id']):
        raise ValueError('禁止跨语言拼接只读前窗：language_id 为句级条件')
    prefix = tail_context(previous, frames, hop_size=hop_size)
    context = prefix['frame_mask'].shape[0]
    token_count = prefix['tokens'].shape[0]
    token_offset = token_count + int(sp_frames > 0)
    offset = context + sp_frames
    result = {}
    # Mel 的自然对数截底与现有声码器一致，不能填成编码零。
    from modules.neural.oral_gain import MEL_LOG_FLOOR
    for name, value in target.items():
        if name in ('loss_frame_mask', 'loss_token_mask', 'context_frames'):
            continue
        if not isinstance(value, torch.Tensor) or value.ndim == 0:
            result[name] = value
            continue
        if name == 'waveform':
            gap = value.new_zeros(sp_frames * hop_size)
            result[name] = torch.cat((prefix[name], gap, value))
            continue
        if name in TOKEN_FIELDS:
            before = prefix.get(name)
            if before is None:
                raise ValueError(f'前句缺少目标句所需的音素字段：{name}')
            if sp_frames:
                fill = (sp_token_id if name == 'tokens' else sp_frames if name == 'token_durations'
                        else True if name in ('token_mask', 'token_note_rest') else 0)
                gap = value.new_full((1, *value.shape[1:]), fill)
                if name == 'duration_score':
                    # 前文与目标之间的静音是独立组，只作上下文，永不参与比例监督。
                    gap[0] = value.new_tensor([1., 1., sp_frames * hop_size / sample_rate, 0., 1.])
                result[name] = torch.cat((before, gap, value))
            else:
                result[name] = torch.cat((before, value))
            continue
        if value.shape[0] != target['frame_mask'].shape[0]:
            raise ValueError(f'未知的目标句时轴字段：{name}')
        before = prefix.get(name, value.new_zeros((context, *value.shape[1:])))
        gap = value.new_zeros((sp_frames, *value.shape[1:]))
        after = value
        if name == 'mel2ph':
            gap.fill_(token_count + 1)
            after = torch.where(value > 0, value + token_offset, value)
        elif name in ('frame_mask', 'audio_frame_mask', 'phone_mask', 'note_rest'):
            gap.fill_(True)
        elif name == 'mel':
            gap.fill_(MEL_LOG_FLOOR)
        elif name in ('state', 'state_target'):
            gap = _silence_state(value, sp_frames)
        elif name == 'note_duration':
            gap.fill_(sp_frames * hop_size / sample_rate)
        elif name in ('note_phase', 'phone_phase') and sp_frames:
            gap = torch.arange(sp_frames, device=value.device, dtype=value.dtype) / sp_frames
        elif name == 'note_id':
            # 前句/间隔使用独立 ID；目标局部 ID 及相位保持原值。
            before = -2 - torch.arange(context, device=value.device, dtype=value.dtype)
            gap.fill_(-1)
        result[name] = torch.cat((before, gap, after))
    result['loss_frame_mask'] = torch.cat((target['frame_mask'].new_zeros(offset),
        loss_frame_mask(target)))
    result['loss_token_mask'] = torch.cat((target['tokens'].new_zeros(token_offset, dtype=torch.bool),
        loss_token_mask(target)))
    result['context_frames'] = target['tokens'].new_tensor(offset)
    return result
