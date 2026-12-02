"""生成约束与录音观察的一致性监督；同时支持 NumPy 和 Torch 布尔数组。"""
from __future__ import annotations
from typing import Any, Mapping


def supervision_mask(batch: Mapping[str, Any]):
    """发声状态/音高的监督：休止与RMVPE有声冲突不能当成可靠发声标签。

    frame_mask 仍表示音频/音素/乐谱的原始覆盖，不能为了降低错误率改写 voiced。
    调用者必须同时报告排除的数量。推理不读取此函数或目标 voiced。
    """
    return batch['frame_mask'] & ~(batch['note_rest'] & batch['voiced'])


def acoustic_supervision_mask(batch: Mapping[str, Any]):
    """声学重建使用真实音频及已知条件的交集，不依赖RMVPE清浊预测。

    音频里的休止、呼吸和底噪同样是可观测的Mel目标。RMVPE在这些段落
    给出非零F0，只表示与乐谱存在分歧；不意味着真实频谱也不存在。
    保留原f0/voiced，不将其改成零；发声/音高和声乐教师仍用上面的严格掩码。
    未知音素/音符尾部与padding继续由原frame_mask排除。
    """
    return batch['frame_mask']
