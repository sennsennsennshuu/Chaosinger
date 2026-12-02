"""Acoustic 气噪目标的显式迁移：完整继承正式父状态，不采用研究更新。

主线接口::

    approval = load_admission('test/artifacts/repair/admission.json')
    candidate = config_from_dict(parent['config'])
    for name, value in approval.document['candidate'].items():
        setattr(candidate.loss, name, value)
    migrated = build_repair_payload(parent, candidate,
                                    parent_sha256=parent_sha, admission=approval)

审批 JSON 使用 ADMISSION_SCHEMA，必须包含 status='passed'、same_parent_sha、
parent_fingerprint、candidate（恰好 LOSS_FIELDS 五项）、candidate_config_hash。
evidence.arms 为 baseline/bridge/repair 三份原始 report.json 的 {path,sha256}；
evidence.comparisons 为 baseline_to_bridge/baseline_to_repair/bridge_to_repair
三份原始比较报告；evidence.protection 和 evidence.blind_listening 为独立评审。
evidence.sources 将研究报告的源码名称映射到实际文件 {path,sha256}。

两份评审都必须 status='passed'，并绑定 same_parent_sha、parent_fingerprint、
candidate_config_hash、audio_identity_sha256、comparison_sha256（完整三对摘要）。
protection.checks 的 quiet_noise/breathiness/spectra/consonants 均需 status='passed'、
evaluated_records>0 和非空 details；blind_listening 还需 independent=true、
blinded=true、非空 listener_id，以及逐句逐路由 results（uid/route/status/details）。
音频指纹由 audio_identity(report_by_arm) 计算。这里只核验证据和明确的主线评审，
不由数值均值自动推断盲听或气声保留，也不改写任何质量门槛。
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
import re
import struct
from types import SimpleNamespace
from typing import Any
import uuid

import torch

from basics.config import Config, PROJECT_ROOT, config_from_dict
from utils.checkpoint import (CheckpointError, _check_public_payload, contained_path,
                              file_sha256, read_checkpoint, stable_hash, validate_rng_state)

ADMISSION_SCHEMA = 'chaosinger.acoustic_repair.admission.v1'
MIGRATION_SCHEMA = 'chaosinger.acoustic_repair.objective_migration.v1'
LOSS_FIELDS = ('reflow_bridge_revision', 'low_energy_mel', 'low_energy_logmel_threshold',
               'low_energy_start_step', 'low_energy_warmup_steps')
ARMS = ('baseline', 'bridge', 'repair')
PAIRS = ('baseline_to_bridge', 'baseline_to_repair', 'bridge_to_repair')
ROUTES = ('aux', 'diff')


def _require(condition: bool, reason: str) -> None:
    if not condition:
        raise CheckpointError('Acoustic 目标迁移拒绝：' + reason)


def _sha(value: Any) -> bool:
    return isinstance(value, str) and re.fullmatch('[0-9a-f]{64}', value) is not None


def _relative_key(value: str | Path) -> str:
    """只规范化相对路径文本；纯函数构造阶段不再访问文件系统。"""
    text = str(value)
    windows = PureWindowsPath(text)
    path = PurePosixPath(text.replace('\\', '/'))
    _require(bool(text.strip()) and not windows.drive and not windows.root
             and not path.is_absolute() and '..' not in path.parts and str(path) != '.',
             '证据必须使用项目内相对路径')
    return path.as_posix()


def _unique(pairs):
    result = {}
    for key, value in pairs:
        _require(key not in result, 'JSON 重复键：' + key)
        result[key] = value
    return result


def _json(raw: bytes) -> dict:
    value = json.loads(raw.decode('utf-8'), object_pairs_hook=_unique)
    _require(isinstance(value, dict), '证据 JSON 必须为映射')
    stable_hash(value)  # 同时拒绝 NaN/Infinity，避免非标准 JSON 偷渡准入。
    return value


@dataclass(frozen=True)
class VerifiedAdmission:
    """文件核验后的不可变快照；build 不读文件，也不接收任意布尔值审批。"""

    source: str
    raw: bytes
    files: tuple[tuple[str, str], ...]
    reports: tuple[tuple[str, bytes], ...]

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.raw).hexdigest()

    @property
    def document(self) -> dict:
        # 每次解析均得到独立容器，调用者不能在核验后原地改变审批内容。
        return _json(self.raw)


def load_admission(path: str | Path, *, expected_sha256: str | None = None) -> VerifiedAdmission:
    """逐文件核 SHA；路径均相对项目根，原始报告和音频字节不允许替换。"""
    source = contained_path(path)
    raw = source.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    _require(expected_sha256 is None or digest == expected_sha256, '审批 SHA256 不符')
    document = _json(raw)
    _require(document.get('schema') == ADMISSION_SCHEMA and document.get('status') == 'passed',
             '质量未通过或审批 schema 不符')
    evidence = document.get('evidence')
    _require(isinstance(evidence, dict), '缺少证据清单')
    files = {_relative_key(path): digest}
    reports = {}

    def verify(reference, *, report=False):
        _require(isinstance(reference, dict) and set(reference) == {'path', 'sha256'}
                 and _sha(reference['sha256']), '文件引用需要 path/sha256')
        target = contained_path(reference['path'])
        relative = _relative_key(reference['path'])
        if report:
            data = target.read_bytes()
            actual = hashlib.sha256(data).hexdigest()
        else:
            data, actual = None, file_sha256(target)
        _require(actual == reference['sha256'], '证据字节/SHA256 不符：' + relative)
        _require(relative not in files or files[relative] == actual, '同路径证据摘要冲突')
        files[relative] = actual
        return data

    for section, names in (('arms', ARMS), ('comparisons', PAIRS)):
        values = evidence.get(section)
        _require(isinstance(values, dict) and set(values) == set(names), '缺少完整三臂/三对比较')
        for name in names:
            data = verify(values[name], report=True)
            reports[section + '/' + name] = data
            if section == 'arms':
                arm = _json(data)
                _require(isinstance(arm.get('evaluation'), list) and arm['evaluation'], '缺少真实音频清单')
                for row in arm['evaluation']:
                    _require(isinstance(row, dict) and isinstance(row.get('files'), dict)
                             and set(row['files']) == {'gt', *ROUTES}
                             and isinstance(row.get('audio_sha256'), dict)
                             and set(row['audio_sha256']) == {'gt', *ROUTES}, '音频路由/摘要不完整')
                    for label, audio in row['files'].items():
                        verify({'path': audio, 'sha256': row['audio_sha256'][label]})
    for name in ('protection', 'blind_listening'):
        reports[name] = verify(evidence.get(name), report=True)
    sources = evidence.get('sources')
    _require(isinstance(sources, dict) and sources, '缺少研究源码字节证据')
    for reference in sources.values():
        verify(reference)
    return VerifiedAdmission(_relative_key(path), raw,
                             tuple(sorted(files.items())), tuple(sorted(reports.items())))


def parent_fingerprint(parent: dict) -> str:
    """审批绑定原配置、数据、身份、时基、参数顺序及训练位置，不依赖文件位置。"""
    metadata = parent['metadata']
    return stable_hash({'config_hash': metadata['config_hash'],
        'data_fingerprint': metadata['data']['fingerprint'], 'registry_hash': parent['registry_hash'],
        'vocabulary_hashes': metadata['vocabulary_hashes'], 'audio': parent['config']['audio'],
        'optimizer_parameter_names': parent['optimizer_parameter_names'], 'progress': parent['progress']})


def audio_identity(reports: dict[str, dict]) -> str:
    """三臂全部固定整句、GT/F0/mask 和原增益文件 SHA 的共同指纹。"""
    return stable_hash({name: reports[name]['evaluation'] for name in ARMS})


def _same(left: Any, right: Any) -> bool:
    """递归逐值/逐位比较，保留类型、Tensor 精度、布局及带符号的零。"""
    if isinstance(left, torch.Tensor):
        return (isinstance(right, torch.Tensor) and left.device.type == right.device.type == 'cpu'
                and left.dtype == right.dtype and left.shape == right.shape
                and left.layout == right.layout == torch.strided and left.stride() == right.stride()
                and torch.equal(left.detach().contiguous().reshape(-1).view(torch.uint8),
                                right.detach().contiguous().reshape(-1).view(torch.uint8)))
    if type(left) is not type(right):
        return False
    if isinstance(left, dict):
        return (left.keys() == right.keys() and all(_same(left[k], right[k]) for k in left)
                and _same(getattr(left, '_metadata', None), getattr(right, '_metadata', None)))
    if isinstance(left, (list, tuple)):
        return len(left) == len(right) and all(_same(a, b) for a, b in zip(left, right))
    if type(left) is float:
        return struct.pack('!d', left) == struct.pack('!d', right)
    return left == right


def assert_inherited_state(parent: dict, migrated: dict) -> None:
    """穷举所有根键；未来新增训练状态也自动受继承约束，不只检查权重。"""
    _require(set(migrated) == set(parent) | {'objective_migration'}, '迁移根键意外增删')
    for key in parent:
        if key not in ('config', 'metadata', 'validation'):
            _require(_same(parent[key], migrated[key]), '训练状态被改变：' + key)
    old = {k: v for k, v in parent['metadata'].items() if k not in ('config', 'config_hash')}
    new = {k: v for k, v in migrated['metadata'].items() if k not in ('config', 'config_hash')}
    _require(_same(old, new), '数据/registry/其它 metadata 被改变')


def _validate_parent(parent: dict, *, allow_previous_objective_migration: bool = False) -> Config:
    """CPU 实际 strict 加载组件；不探测 CUDA、不读语料、不前向或更新参数。"""
    def cpu_only(value):
        if isinstance(value, torch.Tensor):
            _require(value.device.type == 'cpu' and value.layout == torch.strided
                     and not value.requires_grad, '父必须为 CPU 加载的断开计算图状态')
        elif isinstance(value, dict):
            for item in value.values():
                cpu_only(item)
        elif isinstance(value, (list, tuple)):
            for item in value:
                cpu_only(item)

    cpu_only(parent)
    _check_public_payload(parent)
    required = {'ema_state', 'optimizer', 'optimizer_parameter_names', 'scheduler', 'scaler',
                'rng', 'sampler', 'progress', 'exposure', 'waveform_sampling', 'gradients',
                'validation', 'distributed_state', 'waveform_sampling_history'}
    _require(required <= parent.keys(), '父检查点缺少完整训练状态：' + str(sorted(required - parent.keys())))
    # 旧目标迁移入口仍默认拒绝重复采用；显式“仅运行环境迁移”可复用完整
    # 组件校验，并原样继承先前的目标迁移证据，不能因此回退已采用的修复。
    _require(not parent.get('research_updates')
             and (allow_previous_objective_migration or 'objective_migration' not in parent),
             '不允许研究更新或重复迁移冒充正式父')
    config = config_from_dict(parent['config'])
    _require(config.task == 'acoustic' and config.model.source_filter_revision == 2
             and config.loss.waveform_gradient_mode == 'source_only', '父必须为 Acoustic/revision2/source_only')
    _require(config.training.async_validation is True, '父原配置必须已开启 async_validation')
    _require(config.training.optimizer_cls == 'modules.optimizer.muon.Muon_AdamW', '父必须保留 Muon-AdamW')
    progress = parent['progress']
    _require(isinstance(progress, dict) and set(progress) == {
        'step', 'microstep', 'seen_microbatches', 'log_sums', 'log_count'}, '进度字段不完整')
    for name in ('step', 'microstep', 'seen_microbatches', 'log_count'):
        _require(type(progress[name]) is int and progress[name] >= 0, '进度计数无效：' + name)
    step = parent['step']
    _require(step > 0 and step == progress['step'] < config.training.max_steps
             and progress['microstep'] == 0
             and progress['seen_microbatches'] == step * config.training.accumulate_grad_batches,
             '仅接受可继续训练的完整优化器提交点')
    sums = progress['log_sums']
    _require(isinstance(sums, dict) and all(isinstance(k, str) and type(v) in (int, float)
             and math.isfinite(v) for k, v in sums.items()) and (progress['log_count'] > 0 or not sums),
             '日志累积状态无效')
    validation = parent['validation']
    _require(isinstance(validation, dict) and all(validation.get(k) == progress[k]
             for k in ('step', 'microstep', 'seen_microbatches')), '父验证位置不匹配')
    _require(validation.get('status') == 'passed' or (validation.get('status') == 'pending'
             and validation.get('mode') == 'async' and validation.get('reason') in ('queued', 'not_scheduled')),
             '父验证状态无效')
    if validation.get('status') == 'pending':
        job = validation.get('snapshot')
        _require((job is None and validation['reason'] == 'not_scheduled')
                 or (isinstance(job, dict) and validation['reason'] == 'queued'
                     and all(job.get(k) == progress[k] for k in ('step', 'microstep', 'seen_microbatches'))
                     and isinstance(job.get('snapshot_id'), str) and _sha(job.get('snapshot_sha256'))),
                 '父异步验证快照身份不完整')
    stable_hash(validation)
    exposure = parent['exposure']
    _require(isinstance(exposure, dict) and set(exposure) == {'records', 'frames', 'microbatches'}
             and all(type(v) is int and v >= 0 for v in exposure.values()), '曝光账本不完整')
    from training.waveform_sampling import restore_policy
    restore_policy(SimpleNamespace(config=config, progress=progress, waveform_sample_size=None),
                   parent['waveform_sampling'])
    from training.runner import (FrameBatchSampler, ModelEMA, TrainingRunner, WarmupCosine,
        _new_model, _new_optimizer, _validate_optimizer_state, _validate_scaler, _validate_weights)
    from training.distributed import RankBatchSampler
    from training.transfer import apply_freezing
    # fork_rng 仅保护 CPU 随机流；devices=[] 不初始化或恢复任何 GPU RNG。
    with torch.random.fork_rng(devices=[]), torch.device('cpu'):
        model = _new_model(config, parent['metadata']['vocabularies'])
        apply_freezing(model, config.training.frozen_params, enabled=config.training.freezing_enabled)
        _validate_weights(parent['model'], model.state_dict(), '正式父 model')
        model.load_state_dict(parent['model'], strict=True)
        parameters = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
        _require(parent['optimizer_parameter_names'] == [n for n, _ in parameters], '父参数表名称/顺序不符')
        optimizer = _new_optimizer(model, config)
        scheduler = WarmupCosine(optimizer, config)
        _validate_optimizer_state(parent['optimizer'], optimizer, parameters, step)
        scheduler.load_state_dict(parent['scheduler'])
        _require(scheduler.completed_steps == step, '调度器步数不符')
        # 使用同结构的 CPU scaler 验证 fp16 状态，避免构建 CUDA scaler 探测设备。
        _validate_scaler(parent['scaler'], torch.amp.GradScaler('cpu', enabled=config.training.precision == 'fp16'))
        ema = ModelEMA(model, config.training.ema_decay)
        ema.load(parent['ema'], parent['ema_state'], model)
        _require(ema.updates == (step if ema.shadow is not None else 0), 'EMA 更新数不符')
        TrainingRunner._validate_gradients(parent['gradients'], parameters, 0)
    validate_rng_state(parent['rng'], check_cuda=False)
    lengths = [row['frames'] for row in parent['metadata']['data']['splits']['train']['features']]
    states = parent['distributed_state']
    _require(isinstance(states, dict) and set(states) == {'world_size', 'ranks'}
             and type(states['world_size']) is int and states['world_size'] > 0
             and isinstance(states['ranks'], list) and len(states['ranks']) == states['world_size'],
             '分布式完整状态缺失')
    for rank, local in enumerate(states['ranks']):
        _require(isinstance(local, dict) and local.get('rank') == rank, 'rank 身份不符')
        sampler = FrameBatchSampler(lengths, config.training.max_batch_frames,
                                    config.training.max_batch_size, config.training.seed)
        if states['world_size'] > 1:
            sampler = RankBatchSampler(sampler, rank, states['world_size'])
        sampler.load_state_dict(local['sampler'])
        _require(sampler.consumed_batches == progress['seen_microbatches'], '采样游标与进度不符')
        validate_rng_state(local['rng'], check_cuda=False)
        TrainingRunner._validate_gradients(local['gradients'], parameters, 0)
    for name in ('sampler', 'rng', 'gradients'):
        _require(_same(parent[name], states['ranks'][0][name]), '根/rank0 状态不符：' + name)
    return config


def _without_objective(config: dict) -> dict:
    result = deepcopy(config)
    for key in LOSS_FIELDS:
        result['loss'].pop(key, None)
    return result


def _verify_quality(parent: dict, config: dict, parent_sha256: str, approval: VerifiedAdmission) -> dict:
    _require(isinstance(approval, VerifiedAdmission), '必须先 load_admission 核验文件证据')
    document = approval.document
    _require(document.get('schema') == ADMISSION_SCHEMA and document.get('status') == 'passed', '质量未通过')
    candidate = document.get('candidate')
    _require(isinstance(candidate, dict) and set(candidate) == set(LOSS_FIELDS)
             and stable_hash(candidate) == stable_hash({k: config['loss'][k] for k in LOSS_FIELDS}),
             'candidate 必须精确绑定五个目标配置字段')
    bindings = {'same_parent_sha': parent_sha256, 'parent_fingerprint': parent_fingerprint(parent),
                'candidate_config_hash': stable_hash(config)}
    for key, value in bindings.items():
        _require(document.get(key) == value, '审批父/配置指纹不符：' + key)
    raw_reports = dict(approval.reports)
    files = dict(approval.files)
    _require(files.get(approval.source) == approval.sha256, '审批快照摘要不符')
    evidence = document['evidence']

    def report(section, name=None):
        reference = evidence[section] if name is None else evidence[section][name]
        data = raw_reports[section if name is None else section + '/' + name]
        _require(hashlib.sha256(data).hexdigest() == reference['sha256'], '报告快照摘要不符')
        return _json(data)

    arms = {name: report('arms', name) for name in ARMS}
    original = config_from_dict(parent['config']).to_dict()
    research_steps = arms['baseline'].get('steps')
    _require(type(research_steps) is int and research_steps > 0, '共同研究更新数必须为正整数')
    selected_arm = 'repair' if config['loss']['low_energy_mel'] > 0. else 'bridge'
    repair_config = config_from_dict(arms['repair']['config']).to_dict()
    _require(repair_config['loss']['low_energy_mel'] > 0., '完整三臂比较缺少低能补充消融臂')
    identities = []
    for name, arm in arms.items():
        _require(arm.get('status') == 'completed' and arm.get('arm') == name
                 and arm.get('parent_sha256') == parent_sha256
                 and type(arm.get('steps')) is int and arm['steps'] == research_steps
                 and arm.get('formal_updates') == 0, '三臂不是同父同更新数的完整研究')
        _require(config_from_dict(arm['original_config']).to_dict() == original, '研究原配置/父指纹不符')
        arm_config = config_from_dict(arm['config']).to_dict()
        expected = deepcopy(config)
        expected['loss']['reflow_bridge_revision'] = 1 if name == 'baseline' else 2
        expected['loss']['low_energy_mel'] = repair_config['loss']['low_energy_mel'] if name == 'repair' else 0.
        _require(arm_config == expected, '研究臂目标或其它配置不符：' + name)
        if name == selected_arm:
            _require(stable_hash(arm_config) == stable_hash(config), '实际选中臂与审批候选配置不符')
        sources = {key: value['sha256'] for key, value in evidence['sources'].items()}
        _require(arm.get('source_sha256') == sources and bool(sources), '研究源码指纹不符')
        rows = arm.get('rows')
        _require(isinstance(rows, list) and len(rows) == research_steps, '研究更新账本不完整')
        identity = []
        for index, row in enumerate(rows):
            _require(row.get('step') == parent['step'] + index + 1
                     and isinstance(row.get('indices'), list) and bool(row['indices'])
                     and isinstance(row.get('uids'), list) and len(row['uids']) == len(row['indices'])
                     and row.get('records') == len(row['indices'])
                     and type(row.get('frames')) is int and row['frames'] > 0, '研究完整曝光记录无效')
            identity.append({k: row[k] for k in ('step', 'indices', 'uids', 'records', 'frames')})
        expected_exposure = {'records': sum(r['records'] for r in rows),
                             'frames': sum(r['frames'] for r in rows), 'microbatches': research_steps}
        _require(arm.get('exposure_delta') == expected_exposure, '研究曝光总计不符')
        identities.append(identity)
        evaluation = arm['evaluation']
        _require(bool(evaluation) and len({r['uid'] for r in evaluation}) == len(evaluation), '音频句身份缺失/重复')
        for row in evaluation:
            for label in ('gt', *ROUTES):
                relative = _relative_key(row['files'][label])
                _require(files.get(relative) == row['audio_sha256'][label], '音频未经逐文件核验')
            _require(type(row.get('frames')) is int and row['frames'] > 0
                     and len(row.get('mask', [])) == len(row.get('reference_f0', [])) == row['frames']
                     and all(type(v) is bool for v in row['mask']), '音频时基/F0/mask 不完整')
    _require(identities[0] == identities[1] == identities[2], '三臂批序/曝光不同')
    for arm in ARMS[1:]:
        for old, new in zip(arms['baseline']['evaluation'], arms[arm]['evaluation'], strict=True):
            _require(all(old[k] == new[k] for k in ('number', 'uid', 'valid_index', 'frames', 'mask', 'reference_f0'))
                     and old['audio_sha256']['gt'] == new['audio_sha256']['gt'], '三臂 GT/音频身份不同')
    comparison_sha256 = {name: evidence['comparisons'][name]['sha256'] for name in PAIRS}
    expected_items = {(r['uid'], route) for r in arms['baseline']['evaluation'] for route in ROUTES}
    for name in PAIRS:
        comparison = report('comparisons', name)
        baseline, candidate_name = name.split('_to_')
        _require(comparison.get('status') == 'paired_metrics_completed_not_listening_accepted'
                 and comparison.get('baseline') == baseline and comparison.get('candidate') == candidate_name
                 and comparison.get('parent_sha256') == parent_sha256
                 and type(comparison.get('steps_each')) is int and comparison['steps_each'] == research_steps
                 and comparison.get('validation_records') == len(arms['baseline']['evaluation'])
                 and all(comparison.get(k) is True for k in (
                     'all_full_batches_and_exposure_equal', 'final_rng_equal', 'sampler_equal')),
                 '比较报告身份/完整性不符：' + name)
        details = comparison.get('details', [])
        _require(len(details) == len(expected_items) and {(r['uid'], r['route']) for r in details} == expected_items
                 and all(isinstance(r.get('metrics'), dict) and r['metrics'] for r in details)
                 and set(comparison.get('aggregates', {})) == set(ROUTES), '比较缺少全部句/路由指标')
    bindings.update(audio_identity_sha256=audio_identity(arms), comparison_sha256=comparison_sha256)
    _require(document.get('audio_identity_sha256') == bindings['audio_identity_sha256'], '审批音频指纹不符')
    for name in ('protection', 'blind_listening'):
        review = report(name)
        _require(review.get('status') == 'passed' and all(review.get(k) == v for k, v in bindings.items()),
                 '保护/盲听尚未通过或证据指纹不符：' + name)
        if name == 'protection':
            checks = review.get('checks', {})
            for key in ('quiet_noise', 'breathiness', 'spectra', 'consonants'):
                check = checks.get(key, {})
                _require(check.get('status') == 'passed' and type(check.get('evaluated_records')) is int
                         and check['evaluated_records'] > 0 and isinstance(check.get('details'), str)
                         and bool(check['details'].strip()), '保护质量未验收：' + key)
        else:
            _require(review.get('independent') is True and review.get('blinded') is True
                     and isinstance(review.get('listener_id'), str) and bool(review['listener_id'].strip()),
                     '独立盲听身份/程序缺失')
            results = review.get('results', [])
            _require(len(results) == len(expected_items) and {(r['uid'], r['route']) for r in results} == expected_items
                     and all(r.get('status') == 'passed' and isinstance(r.get('details'), str)
                             and bool(r['details'].strip()) for r in results), '独立盲听逐句结果缺失/未通过')
    return {**bindings, 'research_steps_each': research_steps, 'selected_arm': selected_arm}


def build_repair_payload(parent: dict, config: Config | dict, *, parent_sha256: str,
                         admission: VerifiedAdmission) -> dict:
    """纯函数：不读写文件、不消耗训练 RNG、不运行训练，返回独立完整迁移载荷。"""
    _require(_sha(parent_sha256), '父 SHA256 无效')
    old = _validate_parent(parent).to_dict()
    new = config_from_dict(config.to_dict() if isinstance(config, Config) else deepcopy(config)).to_dict()
    _require(stable_hash(_without_objective(old)) == stable_hash(_without_objective(new)),
             '只允许五个 loss 字段变化；输出目录/时基/其它配置必须一致')
    _require(old['loss']['reflow_bridge_revision'] == 1 and new['loss']['reflow_bridge_revision'] == 2
             and old['loss']['low_energy_mel'] == 0. and new['loss']['low_energy_mel'] >= 0.,
             '仅允许 bridge 1→2、low_energy_mel 0→审批非负权重')
    _require(new['loss']['low_energy_start_step'] == parent['step'], '低能起点必须为父 step')
    if new['loss']['low_energy_mel'] > 0.:
        _require(1 <= new['loss']['low_energy_warmup_steps'] <= new['training']['max_steps'] - parent['step'],
                 '启用低能目标须以能完成的正 warmup 渐入')
    bindings = _verify_quality(parent, new, parent_sha256, admission)
    result = deepcopy(parent)
    result['config'] = deepcopy(new)
    result['metadata']['config'] = deepcopy(new)
    result['metadata']['config_hash'] = stable_hash(new)
    result['validation'] = {'status': 'pending', 'mode': 'async', 'reason': 'not_scheduled',
        'snapshot': None, **{k: parent['progress'][k] for k in ('step', 'microstep', 'seen_microbatches')}}
    result['objective_migration'] = {'schema': MIGRATION_SCHEMA, 'parent_sha256': parent_sha256,
        'old_config_hash': parent['metadata']['config_hash'], 'new_config_hash': stable_hash(new),
        'admission_sha256': admission.sha256, 'admission_source': admission.source,
        'evidence_sha256': dict(admission.files), 'candidate': deepcopy(admission.document['candidate']),
        'parent_validation': deepcopy(parent['validation']), 'formal_updates_added': 0,
        'research_updates_adopted': 0, **bindings}
    assert_inherited_state(parent, result)
    _check_public_payload(result)
    return result


def _publish_new(source: Path, target: Path) -> None:
    """同目录原子发布且禁止覆盖；Windows 重命名兼容不支持硬链接的 H: 盘。"""
    if os.name == 'nt':
        # Windows 的 rename 在目标已存在时失败，不使用可覆盖的 replace。
        os.rename(source, target)
    else:
        # POSIX rename 可覆盖目标；用原子硬链接保持相同的不覆盖语义。
        os.link(source, target)


def adopt_repair(parent: str | Path, admission: str | Path, out: str | Path) -> dict:
    """只发布新 .pt 和 .receipt.json；回读成功后提交，不更改正式索引/配置。"""
    parent_path, approval_path, output = (contained_path(p) for p in (parent, admission, out))
    receipt = output.with_suffix('.receipt.json')
    _require(parent_path.suffix.lower() == '.pt' and output.suffix.lower() == '.pt', '父和迁移输出必须为 .pt')
    _require(output != parent_path and output != approval_path and not output.exists()
             and not receipt.exists(), '迁移输出/回执必须为新文件，禁止覆盖')
    approval = load_admission(admission)
    # 同一个句柄计算父 SHA 并加载，避免摘要和加载分别读取不同原子替换版本。
    with parent_path.open('rb') as handle:
        parent_sha = hashlib.file_digest(handle, 'sha256').hexdigest()
        handle.seek(0)
        payload = torch.load(handle, map_location='cpu', weights_only=True)
    candidate = config_from_dict(payload['config'])
    for key, value in approval.document['candidate'].items():
        _require(key in LOSS_FIELDS, '审批含未知 candidate 字段')
        setattr(candidate.loss, key, value)
    migrated = build_repair_payload(payload, candidate, parent_sha256=parent_sha, admission=approval)
    output.parent.mkdir(parents=True, exist_ok=True)
    token = uuid.uuid4().hex
    temporary = output.with_name('.' + output.stem + '.' + token + '.pt')
    receipt_tmp = receipt.with_name('.' + receipt.name + '.' + token + '.tmp')
    published = []
    try:
        with temporary.open('xb') as handle:
            torch.save(migrated, handle)
            handle.flush()
            os.fsync(handle.fileno())
        relative = temporary.relative_to(PROJECT_ROOT).as_posix()
        reloaded = read_checkpoint(relative)
        assert_inherited_state(payload, reloaded)
        _require(_same(migrated, reloaded), '迁移临时文件完整回读不一致')
        for path, expected in approval.files:
            _require(file_sha256(contained_path(path)) == expected, '提交前证据字节变化：' + path)
        _require(file_sha256(parent_path) == parent_sha, '提交前正式父被替换')
        result = {'schema': MIGRATION_SCHEMA, 'status': 'migrated_pending_validation',
            'checkpoint': output.relative_to(PROJECT_ROOT).as_posix(), 'sha256': file_sha256(temporary),
            'parent': parent_path.relative_to(PROJECT_ROOT).as_posix(), 'step': payload['step'],
            'objective_migration': migrated['objective_migration'], 'latest_updated': False, 'config_written': False}
        with receipt_tmp.open('x', encoding='utf-8', newline='\n') as handle:
            json.dump(result, handle, ensure_ascii=False, indent=2, allow_nan=False)
            handle.write('\n')
            handle.flush()
            os.fsync(handle.fileno())
        _require(_json(receipt_tmp.read_bytes()) == result, '回执回读不一致')
        # 最后发布回执表示完成；预检后另一个写者创建同名文件也不会被覆盖。
        _publish_new(temporary, output)
        published.append((output, output.stat().st_ino))
        _publish_new(receipt_tmp, receipt)
        published.append((receipt, receipt.stat().st_ino))
        return result
    except BaseException:
        # 仅撤销本次实际发布且仍是同一 inode 的文件，不触碰他人新写入的产物。
        for path, inode in reversed(published):
            if path.exists() and path.stat().st_ino == inode:
                path.unlink()
        raise
    finally:
        temporary.unlink(missing_ok=True)
        receipt_tmp.unlink(missing_ok=True)
