"""把已验收的一次速度代理显式绑定到完整正式父，绝不采用研究训练状态。"""
from __future__ import annotations

from copy import deepcopy
import json
import os
from pathlib import Path
import uuid

from basics.config import config_from_dict
from training.acoustic_repair_migration import _same, _validate_parent
from utils.checkpoint import CheckpointError, file_sha256, read_checkpoint, stable_hash


SCHEMA = 'chaosinger.flow_velocity.objective_migration.v1'


def require(condition, message):
    if not condition:
        raise CheckpointError('一次速度代理迁移拒绝：' + message)


def candidate_fields(step):
    """只替换新增辅助项；原主 Mel/Flow、波形及完整曝光保持原值。"""
    return {'flow_endpoint_full': 0., 'flow_endpoint_low': 0.,
            'flow_velocity_terminal': .2, 'flow_velocity_terminal_logmel_threshold': -8.,
            'flow_velocity_terminal_revision': 2,
            'flow_velocity_terminal_start_step': step, 'flow_velocity_terminal_warmup_steps': 64}


def assert_state_preserved(parent, result):
    """穷举未来新增根键；旧目标迁移与 runtime 迁移也必须完整继承。"""
    require(set(result) == set(parent) | {'velocity_terminal_migration'}, '根状态增删不符')
    for name in parent:
        if name not in ('config', 'metadata', 'validation'):
            require(_same(parent[name], result[name]), '训练状态改变：' + name)
    old = {k: v for k, v in parent['metadata'].items() if k not in ('config', 'config_hash')}
    new = {k: v for k, v in result['metadata'].items() if k not in ('config', 'config_hash')}
    require(_same(old, new), '数据、身份、运行环境或其它元信息改变')
    expected = config_from_dict(parent['config']).to_dict()
    expected['loss'].update(candidate_fields(parent['step']))
    require(_same(expected, result['config']), '除七项目标字段外改变了配置')
    require(result['metadata']['config'] == expected
            and result['metadata']['config_hash'] == stable_hash(expected), '配置摘要不一致')
    require(result['validation']['status'] == 'pending', '新目标不能沿用旧验证通过声明')


def build_velocity_payload(parent, *, parent_sha256, admission, admission_sha256):
    """CPU 实际验完整父，保存唯一显式目标增量；不启动训练、不改 latest。"""
    _validate_parent(parent, allow_previous_objective_migration=True)
    require('velocity_terminal_migration' not in parent, '不能重复迁移')
    require(admission.get('status') == 'accepted_for_monitored_continuation'
            and admission.get('parent_sha256') == parent_sha256
            and admission.get('formal_updates_adopted') == 0
            and admission.get('final_quality_accepted') is False, '缺少真实的主线采用记录')
    require(admission.get('paired_numerical_noninferiority') is True
            and admission.get('machine_listening_reviewed') is True, '数值非劣及独立机器听评尚未核收')
    require(admission.get('candidate') == candidate_fields(parent['step']), '采用参数与实测候选不符')
    require(parent['metadata']['runtime']['python'].startswith('3.15.'), '必须是真实 Python3.15 迁移父')
    old = config_from_dict(parent['config']).to_dict()
    require(old['task'] == 'acoustic' and old['loss']['waveform_gradient_mode'] == 'source_only'
            and old['loss']['flow'] > 0. and old['loss']['reflow_bridge_revision'] == 1,
            '任务、原Flow或梯度边界不符')
    require(old['loss']['flow_endpoint_full'] > 0. and old['loss']['flow_endpoint_low'] > 0.,
            '本入口只替换此前过慢的完整终点辅助')
    result = deepcopy(parent)
    result['config'] = deepcopy(old)
    result['config']['loss'].update(candidate_fields(parent['step']))
    result['config'] = config_from_dict(result['config']).to_dict()
    result['metadata']['config'] = deepcopy(result['config'])
    result['metadata']['config_hash'] = stable_hash(result['config'])
    result['validation'] = {'status': 'pending', 'mode': 'async', 'reason': 'not_scheduled',
        'snapshot': None, **{k: parent['progress'][k] for k in ('step', 'microstep', 'seen_microbatches')}}
    result['velocity_terminal_migration'] = {'schema': SCHEMA, 'parent_sha256': parent_sha256,
        'admission_sha256': admission_sha256, 'old_config': deepcopy(parent['config']),
        'candidate': candidate_fields(parent['step']), 'previous_validation': deepcopy(parent['validation']),
        'formal_updates_added': 0, 'research_updates_adopted': 0,
        'full_heun_endpoint_equivalent': False, 'final_quality_accepted': False}
    assert_state_preserved(parent, result)
    return result


def load_verified_admission(path):
    """先逐文件核验主线采用记录的证据字节，防止把文件存在当作质量通过。"""
    path = Path(path)
    require(not path.is_absolute() and '..' not in path.parts, '采用记录必须位于项目内')
    document = json.loads(path.read_text(encoding='utf-8'))
    evidence = document.get('evidence')
    require(isinstance(evidence, dict) and {'research', 'comparison', 'machine_listening'} <= evidence.keys(),
            '证据不完整')
    for record in evidence.values():
        target = Path(record['path'])
        require(not target.is_absolute() and '..' not in target.parts
                and file_sha256(target) == record['sha256'], '证据路径或摘要不符')
    research = json.loads(Path(evidence['research']['path']).read_text(encoding='utf-8'))
    require(research.get('status') == 'completed_research_not_formal_adoption'
            and research.get('committed_research_updates') == 256
            and research.get('formal_updates') == 0 and research.get('snapshot_committed') is True,
            '研究未完整保存或被误记为正式更新')
    require(research['parent_sha256'] == document['parent_sha256'], '研究与采用父不一致')
    # read_checkpoint 验的是完整正式父；研究 checkpoint 从不进入本模块恢复链。
    parent = read_checkpoint(document['parent'])
    require(file_sha256(Path(document['parent'])) == document['parent_sha256'], '正式父已变化')
    return parent, document, file_sha256(path)


def install_velocity_continuation(admission_path, evidence_directory):
    """持正式运行锁发布新配置与完整父；原件保留，研究权重永不写入 latest。

    此函数仅作一次明确目标迁移。原生 scripts.train 随后仍会执行实际数据
    准备、完整组件校验及恢复；保存新 latest 不冒充新增训练更新。
    """
    import yaml
    from basics.config import load_config
    from training.runner import _RunLock
    from utils.checkpoint import _atomic_json

    evidence_directory = Path(evidence_directory)
    require(not evidence_directory.is_absolute() and '..' not in evidence_directory.parts,
            '迁移证据必须位于项目内')
    evidence_directory.mkdir(parents=True, exist_ok=False)
    parent, admission, digest = load_verified_admission(admission_path)
    directory = Path(parent['config']['training']['output_dir'])
    require(not directory.is_absolute() and '..' not in directory.parts, '正式运行目录越界')
    lock = _RunLock(directory)
    try:
        old_config, old_latest = directory/'config.yaml', directory/'latest.json'
        require(config_from_dict(parent['config']).to_dict() == load_config(old_config.as_posix()).to_dict(),
                '当前配置与完整父不同，禁止覆盖其它会话更新')
        config_bytes, latest_bytes = old_config.read_bytes(), old_latest.read_bytes()
        (evidence_directory/'previous_config.yaml').write_bytes(config_bytes)
        (evidence_directory/'previous_latest.json').write_bytes(latest_bytes)
        for name, expected in admission.get('source_sha256', {}).items():
            path = Path(name)
            require(not path.is_absolute() and '..' not in path.parts and file_sha256(path) == expected,
                    '正式来源与采用记录不一致：' + name)
        result = build_velocity_payload(parent, parent_sha256=admission['parent_sha256'],
                                        admission=admission, admission_sha256=digest)
        target = directory/f"step_{parent['step']:09d}_{uuid.uuid4().hex}.pt"
        temporary = target.with_suffix('.partial.pt')
        with temporary.open('xb') as handle:
            import torch
            torch.save(result, handle)
            handle.flush()
            os.fsync(handle.fileno())
        reread = read_checkpoint(temporary.as_posix())
        require(_same(result, reread), '完整迁移状态回读不一致')
        assert_state_preserved(parent, reread)
        os.replace(temporary, target)
        index = {'format_version': parent['format_version'], 'checkpoint': target.name,
                 'sha256': file_sha256(target), 'step': parent['step']}
        # 在发布前再次比对读到的原字节；此时仍持有原生训练锁。
        require(old_config.read_bytes() == config_bytes and old_latest.read_bytes() == latest_bytes,
                '正式运行在锁外被修改，保留迁移副本但不切换')
        candidate = old_config.with_suffix('.velocity.pending.yaml')
        with candidate.open('x', encoding='utf-8', newline='\n') as handle:
            yaml.safe_dump(result['config'], handle, allow_unicode=True, sort_keys=False)
            handle.flush()
            os.fsync(handle.fileno())
        require(load_config(candidate.as_posix()).to_dict() == result['config'], '新配置回读不一致')
        record = {'status': 'prepared_not_started', **index, 'checkpoint': target.as_posix(),
            'parent': admission['parent'], 'parent_sha256': admission['parent_sha256'],
            'admission': str(admission_path), 'admission_sha256': digest,
            'old_config_and_latest_preserved': True, 'formal_updates_added': 0,
            'research_updates_adopted': 0, 'final_quality_accepted': False}
        _atomic_json(evidence_directory/'transaction.json', record)
        os.replace(candidate, old_config)
        _atomic_json(old_latest, index)
        record['status'] = 'installed_for_native_formal_restore'
        _atomic_json(evidence_directory/'transaction.json', record)
        return record
    finally:
        lock.close()
