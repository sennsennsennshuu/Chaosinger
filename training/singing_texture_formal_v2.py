"""按用户明确指令采用 0.15/0.15 纹理目标的受监控正式续训。

旧改善筛查未通过的事实保持不变。本模块只迁移原完整正式父，不读取
研究权重；所有未知训练状态原样继承，采用与回退证据独立持久化。
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import uuid

import torch
import yaml

from basics.config import load_config
from training.acoustic_repair_migration import _same, _publish_new
from training.runner import _RunLock
from training.singing_texture_migration import (
    LOSS_DEFAULTS, normalized_config, pending_validation, relative_path,
    require, validate_texture_parent,
)
from utils.checkpoint import _atomic_json, file_sha256, read_checkpoint, stable_hash

SCHEMA = 'chaosinger.singing_texture.formal_strength_v2.v1'
MIGRATION_ROOT = 'singing_texture_strength_v2_migration'


def candidate_fields(step):
    """采用实际完成256步对照的唯一强度与64步渐入，不修改其它目标。"""
    return {**LOSS_DEFAULTS, 'singing_texture': .15, 'flow_singing_texture': .15,
            'singing_texture_start_step': step}


def build_payload(parent, *, parent_sha256, admission, admission_sha256):
    """从完整正式父复制；每个旧状态根及metadata的非配置字段均保持。"""
    normalized = validate_texture_parent(parent)
    require(MIGRATION_ROOT not in parent, '不能重复采用v2')
    require(admission.get('schema') == SCHEMA
        and admission.get('status') == 'explicit_user_monitored_continuation_v2'
        and admission.get('parent_sha256') == parent_sha256
        and admission.get('original_improvement_screen_passed') is False
        and admission.get('final_quality_accepted') is False
        and admission.get('research_updates_adopted') == 0
        and admission.get('machine_listening_reviewed') is True
        and admission.get('paired_numerical_noninferiority') is True,
        '缺少本轮明确采用决定或改写了原筛查')
    fields = candidate_fields(parent['step'])
    require(admission.get('candidate') == fields, '采用参数与实测不符')
    training = normalized['training']
    require(normalized['task'] == 'acoustic'
        and normalized['loss']['waveform_gradient_mode'] == 'source_only'
        and training['max_batch_size'] == 48
        and training['max_batch_frames'] == 50000
        and training['accumulate_grad_batches'] == 1,
        '完整批量、帧预算、累积或波形梯度边界改变')
    result = deepcopy(parent)
    result['config'] = deepcopy(normalized)
    result['config']['loss'].update(fields)
    result['metadata']['config'] = deepcopy(result['config'])
    result['metadata']['config_hash'] = stable_hash(result['config'])
    result['validation'] = pending_validation(parent)
    result[MIGRATION_ROOT] = {
        'schema': SCHEMA, 'parent_sha256': parent_sha256,
        'admission_sha256': admission_sha256, 'old_config': deepcopy(parent['config']),
        'candidate': fields, 'previous_validation': deepcopy(parent['validation']),
        'formal_updates_added': 0, 'research_updates_adopted': 0,
        'original_improvement_screen_passed': False, 'final_quality_accepted': False,
    }
    assert_preserved(parent, result)
    return result


def assert_preserved(parent, result):
    """对完整根集合穷举比较，不用固定的少数张量代替完整恢复验收。"""
    require(set(result) == set(parent) | {MIGRATION_ROOT}, '完整状态根增删错误')
    for key in parent:
        if key not in ('config', 'metadata', 'validation'):
            require(_same(parent[key], result[key]), '训练状态改变：' + key)
    expected = normalized_config(parent)
    expected['loss'].update(candidate_fields(parent['step']))
    require(_same(expected, result['config'])
        and _same(expected, result['metadata']['config'])
        and result['metadata']['config_hash'] == stable_hash(expected), '新配置增量或摘要错误')
    old = {k: v for k, v in parent['metadata'].items() if k not in ('config', 'config_hash')}
    new = {k: v for k, v in result['metadata'].items() if k not in ('config', 'config_hash')}
    require(_same(old, new), '配置之外的身份、数据或运行元信息改变')
    require(_same(result['validation'], pending_validation(parent)), '验证状态应明确待验证')


def _write_new(path, data):
    """独占创建并fsync，失败证据不覆盖。"""
    with path.open('xb') as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())


def _restore(path, data):
    temporary = path.with_name(path.name + '.' + uuid.uuid4().hex + '.rollback')
    _write_new(temporary, data)
    os.replace(temporary, path)


def _verify_admission(path):
    """核原始配对/听评/数值文件与实际核心来源，保留旧筛查false。"""
    document = json.loads(path.read_text(encoding='utf-8'))
    dependencies = {path: file_sha256(path)}
    evidence = document['evidence']
    require({'protocol', 'baseline', 'candidate', 'quality', 'numeric', 'blind_review'} <= set(evidence),
            '采用证据不完整')
    records = {}
    for name, ref in evidence.items():
        target = relative_path(ref['path'])
        require(file_sha256(target) == ref['sha256'], '证据摘要不符：' + name)
        dependencies[target] = ref['sha256']
        records[name] = json.loads(target.read_text(encoding='utf-8'))
    protocol, candidate = records['protocol'], records['candidate']
    require(protocol['parent_sha256'] == document['parent_sha256']
        and protocol['candidate'] == document['candidate']
        and protocol['steps_each'] == 256
        and protocol['status'] == 'completed_research_not_formal_adoption', '真实配对不完整')
    pairing = protocol['pairing']
    require(all(pairing.get(k) is True for k in (
        'all_full_batches_and_exposure_equal', 'final_rng_equal', 'initial_full_state_equal',
        'sampler_equal', 'snapshot_committed_before_loader_eof', 'waveform_sampling_and_history_equal')),
        '完整配对状态未一致')
    require(candidate['snapshot_committed'] is True
        and candidate['committed_research_updates'] == 256
        and candidate['steady_including_load_steps_per_second'] >= 1.8,
        '实机完整更新或速度门槛未通过')
    for arm in ('baseline', 'candidate'):
        require(evidence[arm]['sha256'] == protocol['arms'][arm]['report_sha256'], '配对报告被替换')
    require(records['quality']['completed_utterances'] == 20
        and records['quality']['completed_route_rows'] == 40
        and records['numeric']['quality_report_sha256'] == evidence['quality']['sha256']
        and records['numeric']['improvement_screen_passed'] is False
        and records['numeric']['five_band_evaluable_noninferiority'] is True,
        '质量证据不完整或原失败筛查被改写')
    review = records['blind_review']
    require(review['status'] == 'reviewed_existing_evidence_only'
        and review['server_verification']['confirmed_in_raw_response_streams'] == 9
        and review['numeric_evidence_preserved']['original_numeric_improvement_screen_passed'] is False,
        '已有盲听未核收或未保留原筛查')
    require(protocol['overlay_sha256'].items() <= document['source_sha256'].items(), '实际来源映射不完整')
    for name, digest in document['source_sha256'].items():
        target = relative_path(name)
        require(file_sha256(target) == digest, '正式来源与研究来源不符：' + name)
        dependencies[target] = digest
    return document, dependencies


def install(admission_path, evidence_dir):
    """持原生训练锁、全量回读、原子发布配置/latest，并保留回滚原字节。"""
    admission_path, evidence_dir = relative_path(admission_path), relative_path(evidence_dir)
    admission, dependencies = _verify_admission(admission_path)
    parent_path = relative_path(admission['parent'])
    require(file_sha256(parent_path) == admission['parent_sha256'], '原正式父SHA不符')
    parent = read_checkpoint(parent_path)
    require(parent['step'] == 46000, '必须使用原46000完整正式父')
    dependencies[parent_path] = admission['parent_sha256']
    directory = relative_path(parent['config']['training']['output_dir'])
    require(not evidence_dir.exists() and not directory.is_relative_to(evidence_dir), '交易目录已存在或越界')
    lock = _RunLock(directory)
    swapped = committed = False
    record = None
    config_path, latest_path = directory / 'config.yaml', directory / 'latest.json'
    try:
        config_bytes, latest_bytes = config_path.read_bytes(), latest_path.read_bytes()
        require(file_sha256(config_path) == admission['previous_config_sha256']
            and file_sha256(latest_path) == admission['previous_latest_sha256'], '正式入口原字节变化')
        require(_same(load_config(config_path.as_posix()).to_dict(), normalized_config(parent)), '正式配置与父不同')
        old_index = json.loads(latest_bytes)
        require(old_index['sha256'] == admission['parent_sha256'] and old_index['step'] == 46000,
                'latest已不是指定原正式父')
        evidence_dir.mkdir(parents=True, exist_ok=False)
        _write_new(evidence_dir / 'previous_config.yaml', config_bytes)
        _write_new(evidence_dir / 'previous_latest.json', latest_bytes)
        result = build_payload(parent, parent_sha256=admission['parent_sha256'],
            admission=admission, admission_sha256=dependencies[admission_path])
        target = directory / f"step_{parent['step']:09d}_{uuid.uuid4().hex}.pt"
        temporary = target.with_suffix('.partial.pt')
        with temporary.open('xb') as handle:
            torch.save(result, handle)
            handle.flush()
            os.fsync(handle.fileno())
        reread = read_checkpoint(temporary)
        require(_same(result, reread), '序列化完整回读不一致')
        assert_preserved(parent, reread)
        _publish_new(temporary, target)
        if temporary.exists():
            temporary.unlink()
        pending = directory / ('config.' + uuid.uuid4().hex + '.texture_v2.pending.yaml')
        candidate_bytes = yaml.safe_dump(result['config'], allow_unicode=True, sort_keys=False).encode('utf-8')
        _write_new(pending, candidate_bytes)
        require(_same(load_config(pending.as_posix()).to_dict(), result['config']), '新YAML回读不一致')
        index = {'format_version': parent['format_version'], 'checkpoint': target.name,
                 'sha256': file_sha256(target), 'step': parent['step']}
        record = {'schema': SCHEMA, 'status': 'prepared_not_started',
            'created_utc': datetime.now(timezone.utc).isoformat(), 'checkpoint': target.as_posix(),
            'sha256': index['sha256'], 'step': 46000, 'parent': parent_path.as_posix(),
            'parent_sha256': admission['parent_sha256'], 'admission': admission_path.as_posix(),
            'admission_sha256': dependencies[admission_path], 'candidate': admission['candidate'],
            'original_improvement_screen_passed': False, 'final_quality_accepted': False,
            'formal_updates_added': 0, 'research_updates_adopted': 0,
            'all_original_training_state_preserved': True,
            'lineage_receipt_persists_independently_of_future_checkpoint_root_keys': True}
        _atomic_json(evidence_dir / 'transaction.json', record)
        for path, digest in dependencies.items():
            require(file_sha256(path) == digest, '提交前来源变化：' + str(path))
        require(config_path.read_bytes() == config_bytes and latest_path.read_bytes() == latest_bytes,
                '正式入口被锁外改变')
        # 不改runner热路径：不可变外部谱系收据独立保留，不依赖下次保存未知根。
        lineage = directory / 'singing_texture_v2_adoption.json'
        _write_new(lineage, json.dumps(record, ensure_ascii=False, allow_nan=False, indent=2).encode('utf-8'))
        os.replace(pending, config_path)
        swapped = True
        _atomic_json(latest_path, index)
        record['status'] = 'installed_for_native_formal_restore'
        _atomic_json(evidence_dir / 'transaction.json', record)
        committed = True
        return record
    except BaseException as error:
        if swapped and not committed:
            require(config_path.read_bytes() == candidate_bytes
                and (latest_path.read_bytes() == latest_bytes or json.loads(latest_path.read_bytes()) == index),
                '失败后发现锁外修改，禁止覆盖')
            _restore(config_path, config_bytes)
            _restore(latest_path, latest_bytes)
        if record is not None:
            record.update(status='rolled_back' if swapped else 'aborted_before_publish', error=str(error))
            _atomic_json(evidence_dir / 'transaction.json', record)
        raise
    finally:
        lock.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--admission', required=True)
    parser.add_argument('--evidence-dir', required=True)
    args = parser.parse_args(argv)
    result = install(args.admission, args.evidence_dir)
    print(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2))
    return result


if __name__ == '__main__':
    main()
