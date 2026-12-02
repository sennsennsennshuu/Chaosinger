"""声门辅助目标的显式录音抽样；主声学批次和全局随机流均不改变。

只在用户启用且 source_only 训练时使用。均匀无放回抽取 K 条录音，
以 K 为分母的均值已是完整 N 条逐句均值的无偏估计，不能再乘 N/K。
无偏性只针对未裁剪梯度；全局裁剪、Muon/AdamW 的轨迹仍须质量对照。
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import random


VERSION = 'source_only_uniform_records.v1'


def validate_sample_size(value):
    """0 表示全部；布尔值不当成整数接收，避免意外启用抽样。"""
    if type(value) is not int or value < 0:
        raise ValueError('waveform_samples 必须为非负整数；0表示全部录音')
    return value


def resolve_sample_size(config, *, resume, explicit):
    """统一新训YAML、显式CLI及旧断点策略的优先级。

    新训省略CLI时使用规范化配置；旧断点恢复省略CLI时必须返回None，
    让restore_policy读取原账本，不能因当前YAML默认值改变旧运行语义。
    显式0仍是完整辅助监督，不能被配置中的1覆盖。
    """
    if explicit is None:
        if resume is not None:
            return None
        explicit = getattr(config.training, 'waveform_samples', 0)
    size = validate_sample_size(explicit)
    if size and (config.task != 'acoustic' or config.loss.waveform_gradient_mode != 'source_only'):
        raise ValueError('waveform_samples只允许Acoustic/source_only辅助目标')
    return size


def make_plan(runner, lengths, *, training):
    """由已提交微批计数寻址，不消耗 Python/Torch/NumPy 全局随机流。

    单设备候选先明确拒绝 DDP，而不是猜测跨 rank 的平均和恢复语义。
    排序仅恢复原主批顺序，不改变各子集等概率。K>=N 不创建 gather，
    因而完整录音模式可与原实现逐位比较。
    """
    value = getattr(runner, 'waveform_sample_size', None)
    size = validate_sample_size(0 if value is None else value)
    if not size or not training:
        return None
    if runner.config.task != 'acoustic' or runner.config.loss.waveform_gradient_mode != 'source_only':
        raise ValueError('波形抽样只允许 Acoustic/source_only 辅助目标')
    if runner.distributed.active:
        raise ValueError('当前波形抽样候选尚未验收DDP，拒绝自动启用')
    count = len(lengths)
    if count < 1:
        raise ValueError('波形抽样收到空录音批次')
    counter = runner.progress['seen_microbatches']
    seed = runner.config.training.seed
    rank = runner.distributed.rank
    digest = hashlib.blake2b(f'{VERSION}:{seed}:{counter}:{rank}'.encode('ascii'), digest_size=16).digest()
    selected = list(range(count)) if size >= count else sorted(random.Random(int.from_bytes(digest, 'big')).sample(range(count), size))
    return {'version': VERSION, 'sample_size': size, 'seed': seed, 'microbatch': counter,
            'rank': rank, 'members': selected, 'records': len(selected),
            'available_records': count, 'frames': sum(lengths[i] for i in selected),
            'available_frames': sum(lengths), 'estimator': 'uniform_subset_mean'}


def commit_plan(runner):
    """只在本微批全部前后向和有限性检查成功后累计，不冒记主曝光。"""
    plan = getattr(runner, '_pending_waveform_sampling', None)
    if plan is None:
        return
    if plan['microbatch'] != runner.progress['seen_microbatches']:
        raise RuntimeError('波形抽样计数与待提交主微批不一致')
    state = deepcopy(getattr(runner, 'waveform_sampling_state', None))
    if state is None:
        state = {'version': VERSION, 'sample_size': plan['sample_size'], 'seed': plan['seed'],
                 'started_at_microbatch': plan['microbatch'], 'microbatches': 0,
                 'records': 0, 'available_records': 0, 'frames': 0, 'available_frames': 0}
    if (state['version'], state['sample_size'], state['seed']) != (VERSION, plan['sample_size'], plan['seed']):
        raise RuntimeError('抽样策略不可在活跃微批中静默切换')
    state['microbatches'] += 1
    for name in ('records', 'available_records', 'frames', 'available_frames'):
        state[name] += plan[name]
    state['last_selection'] = deepcopy(plan)
    runner.waveform_sampling_state = state
    runner._pending_waveform_sampling = None


def restore_policy(runner, saved):
    """旧断点默认全部监督；新断点自动恢复策略，显式更改仅允许保存点。

    此策略独立于确定性的离线条件缓存身份；它不改变教师或基础特征。
    更改策略将保留上一策略的完整覆盖账本，不把研究状态当正式权重。
    """
    requested = getattr(runner, 'waveform_sample_size', None)
    if saved is not None:
        if not isinstance(saved, dict) or saved.get('version') != VERSION:
            raise ValueError('波形抽样恢复状态版本不支持')
        validate_sample_size(saved.get('sample_size'))
        if saved.get('seed') != runner.config.training.seed:
            raise ValueError('波形抽样恢复种子不匹配')
        for name in ('started_at_microbatch', 'microbatches', 'records', 'available_records', 'frames', 'available_frames'):
            if type(saved.get(name)) is not int or saved[name] < 0:
                raise ValueError('波形抽样恢复计数损坏：' + name)
        if saved['records'] > saved['available_records'] or saved['frames'] > saved['available_frames']:
            raise ValueError('波形辅助覆盖不能大于可用完整主批覆盖')
        if saved['started_at_microbatch'] + saved['microbatches'] > runner.progress['seen_microbatches']:
            raise ValueError('波形抽样恢复计数超过主训练位置')
    previous = saved['sample_size'] if saved is not None else 0
    size = previous if requested is None else validate_sample_size(requested)
    runner.waveform_sample_size = size
    runner.waveform_sampling_state = deepcopy(saved) if size == previous else None
    runner.waveform_sampling_previous = deepcopy(saved) if size != previous else None
    runner._pending_waveform_sampling = None


def policy_snapshot(runner):
    """尚未到波形起始步也保存策略，避免早期断点恢复后静默回到全量。"""
    state = getattr(runner, 'waveform_sampling_state', None)
    if state is not None:
        return deepcopy(state)
    value = getattr(runner, 'waveform_sample_size', None)
    size = validate_sample_size(0 if value is None else value)
    if not size:
        return None
    return {'version': VERSION, 'sample_size': size, 'seed': runner.config.training.seed,
            'started_at_microbatch': runner.progress['seen_microbatches'], 'microbatches': 0,
            'records': 0, 'available_records': 0, 'frames': 0, 'available_frames': 0}
