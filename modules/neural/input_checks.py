"""模型输入的等价集中检查候选；不修改 NeuralSinger/ScoreEncoder 绑定。

标准 bool frame_mask 路径不做 index[mask] 或动态 nonzero。第一阶段
集中取回空样本、索引与身份范围判定，确认可安全 gather 后，第二
阶段检查有效帧指向的真实音素。身份错误延后报告，保留原检查优先级。
"""
from __future__ import annotations

import torch
from torch.nn import functional as F


def _collect_flags(values, trace=None):
    """整组只回传一个小向量，不能逐标量 bool/item 引入设备等待。"""
    result = torch.stack(values).detach().cpu().tolist()
    if trace is not None:
        trace['host_collections'] = trace.get('host_collections', 0) + 1
        trace.setdefault('stage_sizes', []).append(len(values))
    return result


def validate_model_inputs(model, batch, observation=False, *, trace=None):
    """可作为原 _validate 的未绑定函数使用；成功路径至多两次集中回传。

元数据先沿用原静态检查；合法范围检查完成前绝不 gather，防止 CUDA
越界先触发设备错误。标准训练掩码是 bool；其它 dtype 为保留原原生
异常行为使用兼容索引分支，不将其悄悄强转为 bool 或扩大合法域。
"""
    required = {'tokens', 'mel2ph', 'speaker_id', 'language_id', 'frame_mask', 'note_midi',
                'note_rest', 'note_phase', 'phone_phase', 'note_duration'}
    if observation:
        required |= {'mel', 'f0', 'voiced'}
    missing = required - batch.keys()
    if missing:
        raise ValueError(f'缺少模型输入：{sorted(missing)}')
    mask, index = batch['frame_mask'], batch['mel2ph']
    if (mask.ndim != 2 or index.shape != mask.shape or batch['tokens'].ndim != 2
            or batch['tokens'].shape[0] != mask.shape[0]):
        raise ValueError('模型输入必须遵守 [B,T] / [B,N] 契约')

    empty_frames = (mask.sum(1) == 0).any()
    empty_tokens = (batch['tokens'].ne(0).sum(1) == 0).any()
    phones = batch['tokens'].shape[1]
    native_error = None
    try:
        if mask.dtype == torch.bool:
            # 固定形状的逐元素条件不依赖 True 数量，不产生动态 nonzero。
            bad_valid = (((index < 1) | (index > phones)) & mask).any()
        else:
            # 非标准输入保留原张量索引行为/错误；不进入训练热路径。
            selected = index[mask]
            bad_valid = ((selected < 1) | (selected > phones)).any()
        bad_any = ((index < 0) | (index > phones)).any()
    except (IndexError, RuntimeError, TypeError) as error:
        # 空样本在原顺序中先报错，不能让后续不合法 dtype 提前遮蔽它。
        native_error = error
        bad_valid = empty_frames.new_zeros(())
        bad_any = empty_frames.new_zeros(())
    # 身份必须逐样本提供，禁止长度为一的向量被嵌入层静默广播到整批。
    # 类型、形状和设备属于静态元数据；错误先记下，保留原空样本、索引、
    # 映射和晚期字段检查的优先级。异常身份不在错误设备上执行范围计算。
    identity_errors, identity_ranges = [], []
    for name, embedding in (('speaker_id', model.speaker), ('language_id', model.language)):
        value = batch[name]
        error = None
        if not isinstance(value, torch.Tensor):
            error = f'{name} 必须是 torch.Tensor'
        elif value.dtype != torch.int64:
            error = f'{name} 必须是 torch.int64'
        elif value.shape != (mask.shape[0],):
            error = f'{name} 必须遵守 [B] 契约，且 B 与 frame_mask 一致'
        elif value.device != mask.device:
            error = f'{name} 的设备必须与 frame_mask 一致'
        identity_errors.append(error)
        identity_ranges.append(empty_frames.new_zeros(()) if error is not None else
                               ((value < 0) | (value >= embedding.num_embeddings)).any())
    # 两个范围标志并入原首组回传，不增加逐项 bool/item 或主机同步。
    flags = _collect_flags((empty_frames, empty_tokens, bad_valid, bad_any, *identity_ranges), trace)
    if flags[0] or flags[1]:
        raise ValueError('不允许空音素或全无效帧的样本')
    if native_error is not None:
        raise native_error
    if flags[2]:
        raise ValueError('有效帧的 mel2ph 必须指向 1 开始的有效音素')
    if flags[3]:
        raise ValueError('mel2ph 含越界索引，padding 位置只能使用合法索引或 0')

    gathered = F.pad(batch['tokens'], (1, 0)).gather(1, index)
    if mask.dtype == torch.bool:
        mapped_padding = ((gathered == 0) & mask).any()
    else:
        mapped_padding = (gathered[mask] == 0).any()
    if _collect_flags((mapped_padding,), trace)[0]:
        raise ValueError('有效帧不能指向 padding 音素')
    # 这些元数据错误在原实现中排在 gather 后，不能为了早检查改变错误优先级。
    for name in ('note_midi', 'note_rest', 'note_phase', 'phone_phase', 'note_duration'):
        if batch[name].shape != mask.shape:
            raise ValueError(f'{name} 与 frame_mask 长度不一致')
    if observation and (batch['mel'].shape[:2] != mask.shape
                        or batch['mel'].shape[-1] != model.config.audio['num_mels']):
        raise ValueError('mel 的时间轴/频带数与模型不一致')
    # 先完成所有既有检查，再按歌手、语言顺序报告新增身份错误。
    # 范围判定复用首组结果；合法路径仍然只有两次集中回传。
    for offset, (name, embedding) in enumerate((('speaker_id', model.speaker),
                                               ('language_id', model.language))):
        if identity_errors[offset] is not None:
            raise ValueError(identity_errors[offset])
        if flags[4 + offset]:
            raise ValueError(f'{name} 必须位于 [0, {embedding.num_embeddings}) 范围内')
