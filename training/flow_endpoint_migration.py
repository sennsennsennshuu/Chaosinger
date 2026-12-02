"""Flow 终点目标的显式全状态续接；质量待验收授权不等价于 passed 审批。

本模块仅生成新检查点与回执。正式配置/latest 的切换和训练启动由主线程持锁执行。
协议使用 PROTOCOL_SCHEMA 与 AUTHORIZED_STATUS；必须逐文件绑定正式父、同 5090
baseline/endpoint 256 步报告、raw/EMA 比较和事前质量协议。研究权重永不作为输入。
已做 bgy 数据版本迁移时，协议须额外提供 data_version_migration：root_key、
state_sha256、original_parent（path/sha256）和 receipt（path/sha256）；读取原始父并
逐值比较全部训练状态，确认数据修订仍在 39000 步且没有模型/优化器更新。
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import uuid

import torch

from basics.config import Config, PROJECT_ROOT, config_from_dict
from training.acoustic_repair_migration import (
    _json, _publish_new, _relative_key, _same, _sha, _validate_parent,
    assert_inherited_state, parent_fingerprint,
)
from utils.checkpoint import (
    CheckpointError, _check_public_payload, contained_path, file_sha256,
    read_checkpoint, stable_hash,
)

PROTOCOL_SCHEMA = 'chaosinger.flow_endpoint.monitored_continuation.v1'
MIGRATION_SCHEMA = 'chaosinger.flow_endpoint.objective_migration.v1'
AUTHORIZED_STATUS = 'authorized_monitored_formal_continuation_pending_final_quality'
FORMAL_STEP = 39000
LOSS_FIELDS = (
    'flow_endpoint_full', 'flow_endpoint_low', 'flow_endpoint_low_logmel_threshold',
    'flow_endpoint_start_step', 'flow_endpoint_warmup_steps', 'flow_endpoint_chunk_size',
)
EVIDENCE_FIELDS = ('baseline', 'endpoint', 'comparison_raw', 'comparison_ema', 'quality_protocol')
BANDS = ('100_500_hz', '500_2000_hz', '2000_5000_hz', '5000_10000_hz', '10000_nyquist_hz')
AUTHORIZATION_QUOTE = '根据goal尽快修改完，并开启正式训练'


def _require(condition: bool, reason: str) -> None:
    """任何绑定缺失都拒绝，不把受监控续接解释成最终音质通过。"""
    if not condition:
        raise CheckpointError('Flow 终点续接拒绝：' + reason)


def endpoint_candidate(step: int = FORMAL_STEP) -> dict:
    """固定本次授权的六项增量；桥与旧低能目标没有任何隐式改动。"""
    return dict(zip(LOSS_FIELDS, (.1, .2, -8., step, 64, 4)))


def canonical_config(config: dict | Config) -> dict:
    """仅补齐当前默认字段；历史原始配置另存，绝不重写原检查点。"""
    return config_from_dict(config.to_dict() if isinstance(config, Config) else config).to_dict()


@dataclass(frozen=True)
class VerifiedEndpointProtocol:
    """以原始字节和逐文件摘要冻结核验结果，调用者拿不到可变审批容器。"""

    source: str
    raw: bytes
    files: tuple[tuple[str, str], ...]
    reports: tuple[tuple[str, bytes], ...]
    data_parent_sha256: str | None = None
    data_parent_fingerprint: str | None = None

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.raw).hexdigest()

    @property
    def document(self) -> dict:
        return _json(self.raw)


def _validate_document(document: dict) -> None:
    """新协议必须明确记录授权、质量缺口和原门槛，不能输入旧 passed 审批。"""
    _require(document.get('schema') == PROTOCOL_SCHEMA
             and document.get('status') == AUTHORIZED_STATUS, '需要显式的新受监控续接协议')
    authorization = document.get('authorization', {})
    _require(isinstance(authorization, dict) and authorization.get('authorized_by') == 'user'
             and authorization.get('quote') == AUTHORIZATION_QUOTE
             and authorization.get('formal_continuation') is True, '缺少本次用户收口/正式训练授权')
    for name in ('independent_listening', 'final_quality_accepted', 'quality_gate_passed'):
        _require(document.get(name) is False, '必须如实保留未听审/未通过质量门槛：' + name)
    _require(type(document.get('machine_listening_completed')) is bool
             and document.get('human_listening_completed') is False
             and document.get('independent_listening_accepted') is False
             and document.get('independent_listening_scope') == 'human_acceptance_not_machine_API_completion',
             '机器听评完成、人类听评完成及独立听评接受必须明确分开')
    _require(document.get('quality_thresholds_unchanged') is True, '不得降低原开发筛查建议')
    _require(document.get('thresholds_scope') == 'development_suggestions_not_existing_user_acceptance_criteria',
             '必须区分开发建议和既有用户验收标准')
    _require(type(document.get('parent_step')) is int and document['parent_step'] == FORMAL_STEP,
             '仅接受正式 39000 步完整父')
    for name in ('parent_sha256', 'research_parent_sha256', 'parent_fingerprint', 'candidate_config_hash'):
        _require(_sha(document.get(name)), '缺少父/配置摘要：' + name)
    candidate = document.get('candidate')
    _require(isinstance(candidate, dict) and set(candidate) == set(LOSS_FIELDS)
             and _same(candidate, endpoint_candidate()), '六个终点配置必须精确匹配本次授权')


def _validate_reports(document: dict, reports: dict[str, bytes]) -> None:
    """检查真实配对研究来源及未达标事实；数值结果永远不自动产生 passed。"""
    baseline, endpoint = (_json(reports[k]) for k in ('baseline', 'endpoint'))
    origin = document['research_parent_sha256']
    for name, report in (('baseline', baseline), ('endpoint', endpoint)):
        _require(report.get('status') == 'completed' and report.get('arm') == name
                 and type(report.get('steps')) is int and report['steps'] == 256
                 and type(report.get('formal_updates')) is int and report['formal_updates'] == 0
                 and report.get('parent_sha256') == origin, '研究报告父/臂/256 步不符：' + name)
        _require('5090' in str(report.get('gpu_name', '')), '必须使用真实同 5090 报告')
        _require(report.get('production_quality_accepted') is False, '研究报告不得冒充最终质量接受')
    _require(baseline['gpu_name'] == endpoint['gpu_name'], '两臂 GPU 不同')
    for key in ('original_config', 'exposure_delta'):
        _require(key in baseline and _same(baseline[key], endpoint.get(key)), '研究两臂不配对：' + key)
    # 配对约束是逐批样本/曝光；两种目标的loss数值与耗时本来就会不同。
    batch_keys = ('step', 'indices', 'uids', 'records', 'frames')
    _require(isinstance(baseline.get('rows'), list) and isinstance(endpoint.get('rows'), list)
             and len(baseline['rows']) == len(endpoint['rows']) == 256
             and all(all(k in a and _same(a[k], b.get(k)) for k in batch_keys)
                     for a, b in zip(baseline['rows'], endpoint['rows'])), '研究两臂逐批样本/曝光不一致')
    _require(isinstance(baseline['rows'], list) and len(baseline['rows']) == 256
             and all(type(row.get('step')) is int and row['step'] == FORMAL_STEP + i + 1
                     for i, row in enumerate(baseline['rows'])), '研究提交步序列不完整')
    identities = ('number', 'valid_index', 'uid', 'singer', 'dataset', 'frames', 'mask', 'reference_f0')
    left, right = baseline.get('evaluation'), endpoint.get('evaluation')
    _require(isinstance(left, list) and isinstance(right, list) and len(left) == len(right) == 20,
             '需要同一组 20 条固定整句')
    for a, b in zip(left, right):
        _require(all(k in a and _same(a[k], b.get(k)) for k in identities), '验证整句/F0/mask 身份不符')
        for row in (a, b):
            _require(isinstance(row.get('files'), dict) and set(row['files']) == {'gt', 'aux', 'diff'}
                     and isinstance(row.get('audio_sha256'), dict)
                     and set(row['audio_sha256']) == {'gt', 'aux', 'diff'}
                     and all(_sha(v) for v in row['audio_sha256'].values()), '研究音频清单摘要不完整')
            for path in row['files'].values():
                _relative_key(path)
    objective = endpoint.get('research_objective', {})
    for name, expected in {'full_weight': .1, 'low_weight': .2, 'low_logmel_threshold': -8.,
                           'start_step': FORMAL_STEP, 'warmup_steps': 64,
                           'record_chunk_size': 4, 'steps': 8, 'gradient_target': 'flow_only'}.items():
        _require(objective.get(name) == expected, 'endpoint 研究目标不符：' + name)
    for name in ('comparison_raw', 'comparison_ema'):
        comparison = _json(reports[name])
        _require(comparison.get('status') == 'paired_metrics_completed_not_listening_accepted'
                 and comparison.get('baseline') == 'baseline' and comparison.get('candidate') == 'endpoint'
                 and comparison.get('parent_sha256') == origin and comparison.get('steps_each') == 256
                 and comparison.get('validation_records') == 20, '比较报告配对身份不符：' + name)
        for key in ('all_full_batches_and_exposure_equal', 'final_rng_equal', 'sampler_equal'):
            _require(comparison.get(key) is True, '比较报告轨迹不一致：' + key)
        _require(comparison.get('independent_listening_done') is False
                 and comparison.get('production_quality_accepted') is False, '比较报告听审/质量声明不符')
    raw = _json(reports['comparison_raw'])
    _require(raw.get('evaluation_weights') == 'raw', 'raw 比较必须来自 raw 权重')
    diff = raw['aggregates']['diff']
    quiet = diff['quiet_positive_excess_rms_change_db']
    _require(quiet['count'] == 7 and diff['quiet_improved_fraction'] == 1.
             and abs(quiet['median'] - (-2.388864256077852)) < 1e-9
             and abs(diff['voiced_absolute_level_error_increase_db']['median'] - .5291212526059699) < 1e-9,
             '必须保留本次 7/7、-2.3889 dB、+0.529 dB 的真实结果')
    _require(all(diff['band_log_spectral_mae_increase_db'][b]['voiced']['median'] < 0 for b in BANDS),
             '有声五带改善陈述与报告不符')
    quality = _json(reports['quality_protocol'])
    gates = quality['development_gates_proposed_not_existing_user_acceptance_criteria']
    threshold = gates['quiet_stable_improvement']['median_positive_excess_rms_change_db_max']
    _require(threshold == -3. and quiet['median'] > threshold, '必须保留事前 -3 dB 未达到事实')
    if document['machine_listening_completed']:
        # 历史comparison中的independent_listening_done=false保留原字节；新机器证据独立绑定。
        machine = {}
        for name in ('summary', 'review', 'verification'):
            matches = [data for key, data in reports.items()
                       if key.startswith('additional/') and key.endswith('/' + name + '.json')]
            _require(len(matches) == 1, '已完成机器听评必须绑定summary/review/verification三份原件')
            machine[name] = _json(matches[0])
        summary, review, verification = (machine[k] for k in ('summary', 'review', 'verification'))
        _require(summary.get('status') == 'completed' and summary.get('completed_count') == 9
                 and summary.get('results_count') == 9 and len(summary.get('results', [])) == 9
                 and summary.get('machine_opinion_only') is True
                 and summary.get('human_listening_done') is False
                 and summary.get('production_quality_accepted') is False, '机器听评完成状态不符')
        _require(all(row.get('status') == 'completed'
                     and row.get('model_requested') == 'qwen3.8-omni-flash'
                     and row.get('server_model_confirmed') is True
                     and 'qwen3.8-omni-flash' in row.get('server_models', [])
                     and row.get('usage', {}).get('prompt_tokens_details', {}).get('audio_tokens', 0) > 0
                     for row in summary['results']), '机器听评模型/真实音频用量不符')
        _require(review.get('machine_opinion_only') is True
                 and review.get('production_quality_accepted') is False
                 and verification.get('results') == verification.get('server_model_matches')
                 == verification.get('usage_with_audio_tokens') == 9, '机器听评复核状态不符')
    observation = document.get('observed_quality', {})
    expected = {'quiet_evaluable': 7, 'quiet_improved': 7,
                'raw_quiet_median_change_db': quiet['median'],
                'preregistered_quiet_median_max_db': threshold,
                'raw_voiced_absolute_level_error_median_increase_db':
                    diff['voiced_absolute_level_error_increase_db']['median'],
                'raw_voiced_absolute_level_error_mean_increase_db':
                    diff['voiced_absolute_level_error_increase_db']['mean'],
                'development_voiced_mean_max_db':
                    gates['voiced_and_overall_level_noninferiority']['mean_utterance_increase_db_max'],
                'ema_quiet_median_change_db': _json(reports['comparison_ema'])['aggregates']['diff'][
                    'quiet_positive_excess_rms_change_db']['median'],
                'voiced_spectral_band_medians_change_db':
                    {b: diff['band_log_spectral_mae_increase_db'][b]['voiced']['median'] for b in BANDS}}
    _require(_same(observation, expected), '协议的质量记录与原始比较不一致')


def load_endpoint_protocol(path: str | Path, *, expected_sha256: str | None = None,
                           parent_payload: dict | None = None) -> VerifiedEndpointProtocol:
    """逐个核验证据清单字节；这里只核报告，原音频未读回且不声明已听审。

    parent_payload 仅在显式数据迁移链存在时使用，验证模型、优化器及全部运行状态
    与原始正式父逐值相等；CLI 会在提交前再次核验所有文件，抵御核验后替换。
    """
    source = _relative_key(path)
    raw = contained_path(source).read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    _require(expected_sha256 is None or expected_sha256 == digest, '协议 SHA256 不符')
    document = _json(raw)
    _validate_document(document)
    files, reports = {source: digest}, {}

    def verify(reference: dict, *, report: bool = False) -> bytes | None:
        _require(isinstance(reference, dict) and set(reference) == {'path', 'sha256'}
                 and _sha(reference.get('sha256')), '证据引用必须只有 path/sha256')
        relative = _relative_key(reference['path'])
        target = contained_path(relative)
        data = target.read_bytes() if report else None
        actual = hashlib.sha256(data).hexdigest() if report else file_sha256(target)
        _require(actual == reference['sha256'], '证据文件 SHA256 不符：' + relative)
        _require(relative not in files or files[relative] == actual, '证据摘要冲突')
        files[relative] = actual
        return data

    evidence = document.get('evidence')
    _require(isinstance(evidence, dict) and set(evidence) == set(EVIDENCE_FIELDS), '缺少完整两臂/比较/事前协议证据')
    for name in EVIDENCE_FIELDS:
        reports[name] = verify(evidence[name], report=True)
    # 额外文件只有显式列入后才构成字节核验承诺，不把历史报告内部远端路径说成已复核。
    additional = document.get('additional_evidence', [])
    _require(isinstance(additional, list), 'additional_evidence 必须为文件引用列表')
    for reference in additional:
        reports['additional/' + _relative_key(reference['path'])] = verify(reference, report=True)
    _validate_reports(document, reports)
    migration = document.get('data_version_migration')
    origin_sha = origin_fingerprint = None
    if migration is None:
        _require(document['parent_sha256'] == document['research_parent_sha256'], '更换父必须有显式 bgy 数据迁移链')
    else:
        _require(isinstance(migration, dict) and set(migration) == {
            'root_key', 'state_sha256', 'original_parent', 'receipt'}, 'bgy 数据迁移绑定不完整')
        _require(isinstance(parent_payload, dict), 'bgy 数据迁移需要传入完整父供逐值核验')
        root = migration['root_key']
        _require(isinstance(root, str) and root not in ('model', 'metadata', 'config', 'objective_migration')
                 and root in parent_payload and _sha(migration['state_sha256'])
                 and stable_hash(parent_payload[root]) == migration['state_sha256'], 'bgy 根状态摘要不符')
        verify(migration['receipt'], report=True)
        original_ref = migration['original_parent']
        verify(original_ref)
        original = read_checkpoint(original_ref['path'])
        origin_sha = original_ref['sha256']
        _require(origin_sha == document['research_parent_sha256'], '数据迁移链未追溯至研究同源正式父')
        _validate_parent(original)
        _require(original['step'] == parent_payload['step'] == FORMAL_STEP,
                 '数据版本迁移必须仍在 39000 步')
        _require(set(parent_payload) == set(original) | {root}, '数据迁移除一个显式根标记外意外增删状态')
        for key in original:
            if key not in ('config', 'metadata', 'validation'):
                _require(_same(original[key], parent_payload[key]), '数据迁移改变了训练状态：' + key)
        origin_fingerprint = parent_fingerprint(parent_payload)
    return VerifiedEndpointProtocol(source, raw, tuple(sorted(files.items())), tuple(sorted(reports.items())),
                                    origin_sha, origin_fingerprint)


def build_endpoint_payload(parent: dict, candidate: dict | Config, *, parent_sha256: str,
                           protocol: VerifiedEndpointProtocol) -> dict:
    """纯 CPU 构造，完整继承未来新增根键；只改变六项配置及同位置待验证状态。"""
    _require(isinstance(protocol, VerifiedEndpointProtocol), '必须先逐文件核验显式协议')
    document = protocol.document
    _validate_document(document)
    _validate_reports(document, dict(protocol.reports))
    _require(dict(protocol.files).get(protocol.source) == protocol.sha256, '协议快照 SHA 不符')
    for name in EVIDENCE_FIELDS:
        ref = document['evidence'][name]
        _require(dict(protocol.files).get(ref['path']) == ref['sha256']
                 == hashlib.sha256(dict(protocol.reports)[name]).hexdigest(), '核验快照与清单不符')
    _require(_sha(parent_sha256) and parent_sha256 == document['parent_sha256'], '正式父文件 SHA 不符')
    old_config = _validate_parent(parent)
    _require(parent['step'] == FORMAL_STEP, '研究步/其它正式位置不允许作为本次父')
    _require(parent_fingerprint(parent) == document['parent_fingerprint'], '正式父身份/参数顺序/进度指纹不符')
    if document.get('data_version_migration') is not None:
        _require(protocol.data_parent_sha256 == document['research_parent_sha256']
                 and protocol.data_parent_fingerprint == parent_fingerprint(parent), '数据迁移链未实际核验')
    old, new = old_config.to_dict(), canonical_config(candidate)
    expected = deepcopy(old)
    expected['loss'].update(endpoint_candidate(parent['step']))
    _require(_same(new, expected), '只允许六项 endpoint 目标增量，其余配置必须相同')
    _require(old['loss']['reflow_bridge_revision'] == new['loss']['reflow_bridge_revision'] == 1
             and old['loss']['low_energy_mel'] == new['loss']['low_energy_mel'] == 0.
             and old['loss']['flow_endpoint_full'] == old['loss']['flow_endpoint_low'] == 0.,
             '父必须保留原桥 1、旧低能 0，且尚未开启 endpoint')
    _require(parent['step'] + 64 <= new['training']['max_steps'], '剩余训练长度不足完成 64 步渐入')
    _require(stable_hash(new) == document['candidate_config_hash'], '新配置摘要与显式协议不符')
    result = deepcopy(parent)
    result['config'] = deepcopy(new)
    result['metadata']['config'] = deepcopy(new)
    result['metadata']['config_hash'] = stable_hash(new)
    result['validation'] = {'status': 'pending', 'mode': 'async', 'reason': 'not_scheduled',
        'snapshot': None, **{k: parent['progress'][k] for k in ('step', 'microstep', 'seen_microbatches')}}
    result['objective_migration'] = {
        'schema': MIGRATION_SCHEMA, 'status': AUTHORIZED_STATUS, 'parent_sha256': parent_sha256,
        'research_parent_sha256': document['research_parent_sha256'],
        'parent_fingerprint': parent_fingerprint(parent),
        'config_raw': deepcopy(parent['config']), 'old_config_hash': parent['metadata']['config_hash'],
        'old_config_normalized_hash': stable_hash(old), 'new_config_hash': stable_hash(new),
        'candidate': deepcopy(document['candidate']), 'protocol_source': protocol.source,
        'protocol_sha256': protocol.sha256, 'evidence_sha256': dict(protocol.files),
        'authorization': deepcopy(document['authorization']),
        'observed_quality': deepcopy(document['observed_quality']),
        'parent_validation': deepcopy(parent['validation']), 'formal_updates_added': 0,
        'research_updates_adopted': 0, 'independent_listening': False,
        'independent_listening_scope': document['independent_listening_scope'],
        'machine_listening_completed': document['machine_listening_completed'],
        'human_listening_completed': False, 'independent_listening_accepted': False,
        'final_quality_accepted': False, 'quality_gate_passed': False,
        'quality_thresholds_unchanged': True, 'thresholds_scope': document['thresholds_scope'],
        'audio_bytes_reverified': False,
    }
    # 原有断言穷举根键，因此新增 data_migration 等状态不会因白名单遗漏而丢失。
    assert_inherited_state(parent, result)
    _check_public_payload(result)
    return result


def adopt_endpoint(parent: str | Path, protocol: str | Path, out: str | Path, *,
                   expected_protocol_sha256: str | None = None) -> dict:
    """仅发布完整副本及回执：回读逐位一致、提交前再核 SHA、原子且禁止覆盖。"""
    parent_path, protocol_path, output = (contained_path(p) for p in (parent, protocol, out))
    receipt = output.with_suffix('.receipt.json')
    _require(parent_path.suffix.lower() == output.suffix.lower() == '.pt', '父与输出必须为 .pt')
    _require(output not in (parent_path, protocol_path) and not output.exists()
             and not receipt.exists(), '输出与回执必须不存在，禁止覆盖')
    # 单句柄绑定真实读取版本，不在 SHA 与 torch.load 之间重新按路径打开。
    with parent_path.open('rb') as handle:
        parent_sha = hashlib.file_digest(handle, 'sha256').hexdigest()
        handle.seek(0)
        payload = torch.load(handle, map_location='cpu', weights_only=True)
    approval = load_endpoint_protocol(protocol, expected_sha256=expected_protocol_sha256, parent_payload=payload)
    candidate = canonical_config(payload['config'])
    candidate['loss'].update(approval.document['candidate'])
    migrated = build_endpoint_payload(payload, candidate, parent_sha256=parent_sha, protocol=approval)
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
        reloaded = read_checkpoint(temporary.relative_to(PROJECT_ROOT).as_posix())
        assert_inherited_state(payload, reloaded)
        _require(_same(migrated, reloaded), '迁移文件完整回读不一致')
        for path, expected_sha in approval.files:
            _require(file_sha256(contained_path(path)) == expected_sha, '提交前证据发生变化：' + path)
        _require(file_sha256(parent_path) == parent_sha, '提交前正式父被替换')
        result = {'schema': MIGRATION_SCHEMA, 'status': AUTHORIZED_STATUS,
            'engineering_status': 'migrated_cpu_readback_verified_pending_validation',
            'checkpoint': output.relative_to(PROJECT_ROOT).as_posix(), 'sha256': file_sha256(temporary),
            'parent': parent_path.relative_to(PROJECT_ROOT).as_posix(), 'step': payload['step'],
            'objective_migration': migrated['objective_migration'],
            'formal_training_started': False, 'latest_updated': False, 'config_written': False,
            'independent_listening': False,
            'independent_listening_scope': approval.document['independent_listening_scope'],
            'machine_listening_completed': approval.document['machine_listening_completed'],
            'human_listening_completed': False, 'independent_listening_accepted': False,
            'final_quality_accepted': False}
        with receipt_tmp.open('x', encoding='utf-8', newline='\n') as handle:
            json.dump(result, handle, ensure_ascii=False, indent=2, allow_nan=False)
            handle.write('\n')
            handle.flush()
            os.fsync(handle.fileno())
        _require(_json(receipt_tmp.read_bytes()) == result, '回执回读不一致')
        _publish_new(temporary, output)
        published.append((output, output.stat().st_ino))
        _publish_new(receipt_tmp, receipt)
        published.append((receipt, receipt.stat().st_ino))
        return result
    except BaseException:
        # 只撤回本次创建且身份未被替换的产物，不回退任何其他编辑者的文件。
        for path, inode in reversed(published):
            if path.exists() and path.stat().st_ino == inode:
                path.unlink()
        raise
    finally:
        temporary.unlink(missing_ok=True)
        receipt_tmp.unlink(missing_ok=True)
