"""终点辅助的可恢复完整录音 HT 抽样；默认关闭，不修改主批及主随机流。

此 helper 尚未接入正式 runner/checkpoint。建议接线顺序：
1. CPU预检与恢复使用 restore_policy；旧断点无字段时保持完整终点监督。
2. 新优化器更新开始时 make_plan，交给 flow_endpoint_objective_sampled；
   仍用原全 B×T×F 分母和 1/π，原48条 Mel/Reflow 前后向完全保留。
3. record_result 在 optimizer 前验证并暂存辅助统计；任何异常调用 rollback_plan。
4. 原优化器/GradScaler/参数有限性/EMA/LR等全部成功，且主 step/seen 已提交后，
   才调用 commit_plan(optimizer_updated=True)，随后才允许普通 checkpoint。
5. _payload 使用 policy_snapshot；_restore 用 restore_policy。新字段及策略迁移
   由主线显式接入，不能把此模块导入等同正式采用或质量非劣通过。

与 waveform_sampling 采用相近 runner 属性/API，但本项必须在优化器成功后提交，
不能照搬其微批阶段提交位置。当前明确仅支持单rank、累积1；一阶无偏不意味着
裁剪后梯度、Muon/AdamW轨迹或音质无偏。方差账本不伪称梯度方差或标签置信度。
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import math
from numbers import Real

import torch

from modules.neural.flow_endpoint_fast import make_endpoint_sample_plan


VERSION = 'flow_endpoint_complete_record_ht_policy.v1'
ESTIMATOR_VERSION = 'endpoint.uniform_complete_record_ht.v1'
_COUNTS = ('updates', 'executed_updates', 'records', 'available_records', 'frames', 'available_frames')


def validate_policy(sample_size=0, update_probability=1.):
    """0明确表示不启用抽样；关闭时不得携带会被忽略的间歇概率。"""
    if type(sample_size) is not int or sample_size < 0:
        raise ValueError('endpoint_samples 必须为非负整数；0表示原全量终点')
    if (isinstance(update_probability, bool) or not isinstance(update_probability, Real)
            or not math.isfinite(update_probability) or not 0. < update_probability <= 1.
            or (sample_size == 0 and update_probability != 1.)):
        raise ValueError('endpoint_update_probability 范围(0,1]；关闭时必须为1')
    return sample_size, float(update_probability)


def _position(runner):
    step, micro, seen = (runner.progress.get(key) for key in ('step', 'microstep', 'seen_microbatches'))
    if any(type(value) is not int or value < 0 for value in (step, micro, seen)):
        raise ValueError('终点抽样要求合法主训练 step/microstep/seen_microbatches')
    return step, micro, seen


def _context(runner):
    if (runner.config.task != 'acoustic'
            or runner.config.training.accumulate_grad_batches != 1
            or runner.config.loss.waveform_gradient_mode != 'source_only'):
        raise ValueError('当前终点抽样仅验收Acoustic、累积1及既有source_only路线')
    distributed = getattr(runner, 'distributed', None)
    if distributed is not None and (distributed.active or distributed.rank != 0):
        raise ValueError('终点抽样事务尚未验收DDP，拒绝自动启用')
    seed = runner.config.training.seed
    if type(seed) is not int or seed < 0:
        raise ValueError('训练种子必须为非负整数')
    return seed


def _rng_sha(state):
    return hashlib.sha256(state.numpy().tobytes()).hexdigest()


def _empty_state(runner, size, probability, seed):
    step, micro, seen = _position(runner)
    if micro:
        raise ValueError('新终点抽样策略只能在完整优化器边界建立')
    generator = torch.Generator(device='cpu').manual_seed((seed + 17971) % (2**63 - 1))
    rng = generator.get_state().clone()
    return {'version': VERSION, 'estimator_version': ESTIMATOR_VERSION,
            'sample_size': size, 'update_probability': probability, 'seed': seed,
            'started_at_step': step, 'started_at_microbatch': seen,
            'last_committed_step': step, 'last_committed_microbatch': seen,
            **{key: 0 for key in _COUNTS}, 'ht_estimated_records': 0., 'ht_estimated_frames': 0.,
            'loss_estimate_moments': {'count': 0, 'mean': 0., 'm2': 0.},
            'conditional_variance': {'available_updates': 0, 'unavailable_updates': 0, 'sum': 0.},
            'variance_scope': 'conditional_scalar_loss_only; temporal_moments_mix_batches_and_model_versions',
            'gradient_variance_measured': False, 'generator_state': rng,
            'generator_state_sha256': _rng_sha(rng), 'last_selection': None}


def _validate_saved(runner, saved, seed):
    """CPU校验状态与主训练位置；不创建GPU、不扫描数据或加载模型。"""
    if (not isinstance(saved, dict) or saved.get('version') != VERSION
            or saved.get('estimator_version') != ESTIMATOR_VERSION or saved.get('seed') != seed):
        raise ValueError('终点抽样恢复版本或训练种子不匹配')
    size, probability = validate_policy(saved.get('sample_size'), saved.get('update_probability'))
    if not size:
        raise ValueError('关闭策略使用None，不接受伪启用的零样本状态')
    for key in (*_COUNTS, 'started_at_step', 'started_at_microbatch', 'last_committed_step', 'last_committed_microbatch'):
        if type(saved.get(key)) is not int or saved[key] < 0:
            raise ValueError('终点抽样恢复计数损坏：' + key)
    step, micro, seen = _position(runner)
    if (micro or saved['last_committed_step'] > step or saved['last_committed_microbatch'] > seen
            or saved['started_at_step'] + saved['updates'] > saved['last_committed_step']
            or saved['started_at_microbatch'] + saved['updates'] > saved['last_committed_microbatch']
            or saved['executed_updates'] > saved['updates']
            or saved['records'] > saved['available_records'] or saved['frames'] > saved['available_frames']
            or saved['records'] > size * saved['executed_updates']):
        raise ValueError('终点抽样账本超过主训练位置或完整可用曝光')
    for key in ('ht_estimated_records', 'ht_estimated_frames'):
        value = saved.get(key)
        if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value) or value < 0.:
            raise ValueError('HT曝光估计必须有限且非负')
    moments, variance = saved.get('loss_estimate_moments', {}), saved.get('conditional_variance', {})
    if (type(moments.get('count')) is not int or moments.get('count') != saved['updates']
            or any(isinstance(moments.get(key), bool) or not isinstance(moments.get(key), Real)
                   or not math.isfinite(moments[key]) or moments[key] < 0. for key in ('mean', 'm2'))
            or any(type(variance.get(key)) is not int or variance[key] < 0
                   for key in ('available_updates', 'unavailable_updates'))
            or variance['available_updates'] + variance['unavailable_updates'] != saved['updates']
            or isinstance(variance.get('sum'), bool) or not isinstance(variance.get('sum'), Real)
            or not math.isfinite(variance['sum']) or variance['sum'] < 0.):
        raise ValueError('终点损失估计/方差账本损坏')
    rng = saved.get('generator_state')
    if (not isinstance(rng, torch.Tensor) or rng.device.type != 'cpu'
            or rng.dtype != torch.uint8 or rng.ndim != 1 or _rng_sha(rng) != saved.get('generator_state_sha256')):
        raise ValueError('终点局部Generator状态或摘要损坏')
    torch.Generator(device='cpu').set_state(rng)
    return size, probability


def restore_policy(runner, saved=None, *, allow_policy_change=False):
    """None请求表示恢复；旧断点默认关闭。策略变更须在保存点显式允许。

    主线应归档 endpoint_sampling_previous；本模块不修改正式历史或checkpoint schema。
    """
    if type(allow_policy_change) is not bool:
        raise ValueError('allow_policy_change必须是明确布尔值')
    if getattr(runner, '_pending_endpoint_sampling', None) is not None:
        raise RuntimeError('存在未提交终点计划，不能恢复或切换策略')
    step, micro, seen = _position(runner)
    del step, seen
    if micro or not getattr(runner, 'safe_to_save', True):
        raise ValueError('终点策略恢复只接受完整优化器保存点')
    seed = runner.config.training.seed
    previous = _validate_saved(runner, saved, seed) if saved is not None else (0, 1.)
    requested_size = getattr(runner, 'endpoint_sample_size', None)
    requested_probability = getattr(runner, 'endpoint_update_probability', None)
    selected = validate_policy(previous[0] if requested_size is None else requested_size,
                               previous[1] if requested_probability is None else requested_probability)
    if saved is not None and selected != previous and not allow_policy_change:
        raise ValueError('不能静默改变已保存终点抽样策略；需显式保存点迁移')
    if selected[0]:
        seed = _context(runner)
    state = (deepcopy(saved) if selected == previous and saved is not None
             else _empty_state(runner, *selected, seed) if selected[0] else None)
    runner.endpoint_sample_size, runner.endpoint_update_probability = selected
    runner.endpoint_sampling_previous = deepcopy(saved) if selected != previous else None
    runner.endpoint_sampling_state = state
    runner.endpoint_sampling_generator = (torch.Generator(device='cpu').set_state(state['generator_state'])
                                          if state is not None else None)
    runner._pending_endpoint_sampling = None


def make_plan(runner, lengths, *, training=True):
    """准备但不提交抽样；权威Generator仅在完整优化器成功后前移。

    lengths由CPU取批器提供原每行有效帧数，不是padding长度；不读取CUDA计数。
    同一步重复调用仅能取回同一几何计划；不同主批必须先显式回滚。
    """
    size = getattr(runner, 'endpoint_sample_size', None)
    probability = getattr(runner, 'endpoint_update_probability', None)
    size, probability = validate_policy(0 if size is None else size, 1. if probability is None else probability)
    saved = getattr(runner, 'endpoint_sampling_state', None)
    if saved is not None and (saved['sample_size'], saved['update_probability']) != (size, probability):
        raise RuntimeError('不能在活跃更新中静默改写或关闭终点抽样策略')
    if not training or not size:
        return None
    _context(runner)
    step, micro, seen = _position(runner)
    if micro:
        raise ValueError('尚未验收梯度累积中的终点抽样事务')
    lengths = tuple(lengths)
    if not lengths or any(type(value) is not int or value < 0 for value in lengths):
        raise ValueError('完整主批有效帧数必须为非空非负整数序列')
    if getattr(runner, 'endpoint_sampling_state', None) is None:
        restore_policy(runner)
    saved = runner.endpoint_sampling_state
    if (saved['sample_size'], saved['update_probability']) != (size, probability):
        raise RuntimeError('不能在活跃更新中静默改写终点抽样策略')
    pending = getattr(runner, '_pending_endpoint_sampling', None)
    if pending is not None:
        if (pending['step'], pending['microbatch'], pending['lengths']) != (step, seen, lengths):
            raise RuntimeError('终点待提交计划与当前主批/训练位置不一致')
        return pending['plan']
    generator = runner.endpoint_sampling_generator
    if not torch.equal(generator.get_state(), runner.endpoint_sampling_state['generator_state']):
        raise RuntimeError('权威终点Generator被事务外修改')
    local = torch.Generator(device='cpu').set_state(generator.get_state())
    plan = make_endpoint_sample_plan(len(lengths), min(size, len(lengths)), local,
        update_probability=runner.endpoint_update_probability)
    runner._pending_endpoint_sampling = {'plan': plan, 'seal': deepcopy(plan.ledger()),
        'step': step, 'microbatch': seen, 'lengths': lengths, 'result': None}
    return plan


def record_result(runner, estimator_ledger):
    """优化器前验收估计器回执，仅暂存；不移动Generator，不累计辅助或主曝光。"""
    pending = getattr(runner, '_pending_endpoint_sampling', None)
    if pending is None or _position(runner) != (pending['step'], 0, pending['microbatch']):
        raise RuntimeError('没有匹配当前优化器更新的终点计划')
    plan = pending['plan']
    if plan.ledger() != pending['seal']:
        raise RuntimeError('终点计划或Generator载荷被调用方修改')
    if not isinstance(estimator_ledger, dict) or any(estimator_ledger.get(key) != value for key, value in pending['seal'].items()):
        raise ValueError('终点估计器回执与实际抽样策略不匹配')
    values = estimator_ledger.get('sampled_record_weighted_global_contributions')
    if (not isinstance(values, list) or len(values) != len(plan.indices)
            or any(isinstance(value, bool) or not isinstance(value, Real)
                   or not math.isfinite(value) or value < 0. for value in values)
            or estimator_ledger.get('executed') is not bool(plan.indices)):
        raise ValueError('终点逐录音贡献数量或数值无效')
    for key in ('global_full_denominator', 'global_low_denominator'):
        value = estimator_ledger.get(key)
        if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value) or value < 1.:
            raise ValueError('终点全局分母必须保持原全B有限正值')
    variance = estimator_ledger.get('conditional_record_total_variance_estimate')
    if (len(values) <= 1 and variance is not None) or (len(values) > 1 and
            (isinstance(variance, bool) or not isinstance(variance, Real) or not math.isfinite(variance) or variance < 0.)):
        raise ValueError('条件记录方差口径无效，m<=1必须明确不可估')
    result = {'loss_estimate': math.fsum(values) / plan.inclusion_probability,
              'conditional_variance': variance,
              'global_full_denominator': float(estimator_ledger['global_full_denominator']),
              'global_low_denominator': float(estimator_ledger['global_low_denominator'])}
    if not math.isfinite(result['loss_estimate']):
        raise ValueError('HT补权后的辅助损失非有限，禁止进入优化器')
    if pending['result'] is not None and pending['result'] != result:
        raise RuntimeError('同一待提交计划收到不同结果')
    pending['result'] = result


def rollback_plan(runner):
    """仅丢弃未更新计划；不能假称回滚已经成功的真实优化器更新。"""
    pending = getattr(runner, '_pending_endpoint_sampling', None)
    if pending is None:
        return False
    if _position(runner) != (pending['step'], 0, pending['microbatch']):
        raise RuntimeError('主训练位置已经前移，不能仅回滚辅助账本冒充模型回滚')
    if not torch.equal(runner.endpoint_sampling_generator.get_state(), pending['plan'].generator_state_before):
        raise RuntimeError('终点Generator在事务外被修改，拒绝静默覆盖')
    runner._pending_endpoint_sampling = None
    return True


def commit_plan(runner, *, optimizer_updated):
    """真实完整优化器成功后唯一提交点；单纯完成反向或finite检查不够。"""
    if type(optimizer_updated) is not bool:
        raise ValueError('optimizer_updated必须是原优化器是否完整提交的布尔结果')
    pending = getattr(runner, '_pending_endpoint_sampling', None)
    if pending is None:
        return False
    if not optimizer_updated:
        rollback_plan(runner)
        return False
    if (_position(runner) != (pending['step'] + 1, 0, pending['microbatch'] + 1)
            or pending['result'] is None or not getattr(runner, 'safe_to_save', False)):
        raise RuntimeError('主优化器、有限性与主位置尚未完整提交，不能累计终点辅助')
    plan, result = pending['plan'], pending['result']
    if (plan.ledger() != pending['seal'] or not torch.equal(runner.endpoint_sampling_generator.get_state(),
                                                          plan.generator_state_before)):
        raise RuntimeError('终点计划或权威随机流在提交前被改写')
    state = deepcopy(runner.endpoint_sampling_state)
    state['updates'] += 1
    state['executed_updates'] += int(bool(plan.indices))
    for key, amount in (('records', len(plan.indices)), ('available_records', len(pending['lengths'])),
                        ('frames', sum(pending['lengths'][index] for index in plan.indices)),
                        ('available_frames', sum(pending['lengths']))):
        state[key] += amount
    state['ht_estimated_records'] += len(plan.indices) / plan.inclusion_probability
    state['ht_estimated_frames'] += sum(pending['lengths'][index] for index in plan.indices) / plan.inclusion_probability
    moments = state['loss_estimate_moments']
    moments['count'] += 1
    delta = result['loss_estimate'] - moments['mean']
    moments['mean'] += delta / moments['count']
    moments['m2'] += delta * (result['loss_estimate'] - moments['mean'])
    variance = state['conditional_variance']
    if result['conditional_variance'] is None:
        variance['unavailable_updates'] += 1
    else:
        variance['available_updates'] += 1
        variance['sum'] += result['conditional_variance']
    state['last_selection'] = {**deepcopy(pending['seal']), **result,
        'step': pending['step'], 'microbatch': pending['microbatch'],
        'selected_frames': sum(pending['lengths'][index] for index in plan.indices),
        'available_frames': sum(pending['lengths'])}
    state['last_committed_step'], _, state['last_committed_microbatch'] = _position(runner)
    state['generator_state'] = plan.generator_state_after.clone()
    state['generator_state_sha256'] = _rng_sha(state['generator_state'])
    # 先在副本中构造并校验可恢复结果，再发布内存状态；期间绝不改主曝光账本。
    _validate_saved(runner, state, state['seed'])
    runner.endpoint_sampling_generator.set_state(state['generator_state'])
    runner.endpoint_sampling_state = state
    runner._pending_endpoint_sampling = None
    return True


def policy_snapshot(runner):
    """只快照已经提交的局部随机流与辅助账本；未提交计划不得混入正常断点。"""
    if getattr(runner, '_pending_endpoint_sampling', None) is not None:
        raise RuntimeError('未提交终点计划只能留诊断，不能发布普通训练断点')
    state = getattr(runner, 'endpoint_sampling_state', None)
    requested_size = getattr(runner, 'endpoint_sample_size', None)
    requested_probability = getattr(runner, 'endpoint_update_probability', None)
    selected = validate_policy(0 if requested_size is None else requested_size,
                               1. if requested_probability is None else requested_probability)
    if state is not None and (state['sample_size'], state['update_probability']) != selected:
        raise RuntimeError('终点请求策略与已提交状态不一致，不能写入普通断点')
    if state is None:
        if not selected[0]:
            return None
        restore_policy(runner)
        state = runner.endpoint_sampling_state
    _validate_saved(runner, state, runner.config.training.seed)
    if not torch.equal(runner.endpoint_sampling_generator.get_state(), state['generator_state']):
        raise RuntimeError('终点权威Generator与已提交快照不一致')
    return deepcopy(state)
