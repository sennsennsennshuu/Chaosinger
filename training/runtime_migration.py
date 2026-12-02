"""显式迁移运行环境，逐值继承完整正式状态，不修改数据、教师或训练目标。

旧检查点和 utils.checkpoint 的严格 runtime 检查均保持。只创建具有新运行
环境声明的独立断点；切换 latest、重启正式进程由持锁的主线另行执行。
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import json
import os
from pathlib import Path
import platform
import sys
import uuid

import numpy as np
import torch

from training.acoustic_repair_migration import _same, _validate_parent, _publish_new
from utils.checkpoint import (
    CheckpointError, PROJECT_ROOT, _check_public_payload, contained_path,
    file_sha256, read_checkpoint, stable_hash,
)

SCHEMA = 'chaosinger.training.runtime-migration.v1'
RUNTIME_FIELDS = {'python', 'torch', 'numpy', 'platform'}


def runtime_identity():
    """与正式 prepare 的 runtime 字段保持相同定义，不伪写目标版本。"""
    return {'python': platform.python_version(), 'torch': str(torch.__version__),
            'numpy': str(np.__version__), 'platform': sys.platform}


def _require(condition, message):
    if not condition:
        raise CheckpointError('运行环境迁移拒绝：' + message)


def assert_runtime_state_preserved(parent, migrated):
    """枚举全部根状态与元信息；未来新增状态也不能在迁移中悄悄丢失。"""
    _require(set(migrated) == set(parent) | {'runtime_migration'}, '根字段意外增删')
    for name, original in parent.items():
        if name not in ('metadata', 'validation', 'runtime_migration'):
            _require(_same(original, migrated[name]), '完整状态发生变化：' + name)
    old = {key: value for key, value in parent['metadata'].items() if key != 'runtime'}
    new = {key: value for key, value in migrated['metadata'].items() if key != 'runtime'}
    _require(_same(old, new), '数据、目标、词表或其它元信息发生变化')
    receipt = migrated['runtime_migration']
    _require(_same(receipt['previous_validation'], parent['validation']), '旧验证证据丢失')
    _require(_same(receipt['previous_migration'], parent.get('runtime_migration')), '旧迁移记录丢失')
    _require(receipt['runtime_after'] == migrated['metadata']['runtime'], '新环境记录不符')
    _require(receipt['runtime_before'] == parent['metadata']['runtime'], '原环境记录不符')
    pending = {'status': 'pending', 'mode': 'async', 'reason': 'not_scheduled', 'snapshot': None,
        **{name: parent['progress'][name] for name in ('step', 'microstep', 'seen_microbatches')}}
    _require(migrated['validation'] == pending, '新环境不能沿用旧环境的质量通过状态')
    _require(receipt['formal_updates_added'] == 0 and receipt['final_quality_accepted'] is False,
             '迁移不能伪造更新或最终验收')


def build_runtime_payload(parent, new_runtime, *, parent_sha256):
    """实际加载 CPU 模型、Muon/AdamW、EMA、调度器及采样/RNG 后才生成副本。

    CUDA 随机状态在这里逐字节保留并做格式核验；最终 GPU Generator 的
    试载留给新 env 的原生 _restore，不把 CPU 校验夸大为已启动正式训练。
    """
    _require(isinstance(new_runtime, dict) and set(new_runtime) == RUNTIME_FIELDS
             and all(isinstance(value, str) and value for value in new_runtime.values()), '新环境字段不完整')
    old_runtime = parent.get('metadata', {}).get('runtime')
    _require(isinstance(old_runtime, dict) and set(old_runtime) == RUNTIME_FIELDS, '原环境字段不完整')
    _require(new_runtime['python'].startswith('3.15.'), '本次用户授权目标必须为 Python3.15')
    _require(old_runtime['platform'] == new_runtime['platform'], '不支持同时更换操作系统')
    _require(old_runtime != new_runtime, '环境未改变，不重复创建迁移断点')
    _require(isinstance(parent_sha256, str) and len(parent_sha256) == 64
             and all(char in '0123456789abcdef' for char in parent_sha256), '父SHA256无效')
    # 仅允许已有正式目标迁移原样继承；不会再次执行目标迁移或改变六项权重。
    _validate_parent(parent, allow_previous_objective_migration=True)
    result = deepcopy(parent)
    result['metadata']['runtime'] = deepcopy(new_runtime)
    result['validation'] = {'status': 'pending', 'mode': 'async', 'reason': 'not_scheduled',
        'snapshot': None, **{name: parent['progress'][name]
                            for name in ('step', 'microstep', 'seen_microbatches')}}
    result['runtime_migration'] = {
        'schema': SCHEMA, 'parent_sha256': parent_sha256,
        'runtime_before': deepcopy(old_runtime), 'runtime_after': deepcopy(new_runtime),
        'previous_validation': deepcopy(parent['validation']),
        'previous_migration': deepcopy(parent.get('runtime_migration')),
        'data_fingerprint_unchanged': parent['metadata']['data']['fingerprint'],
        'config_hash_unchanged': parent['metadata']['config_hash'],
        'authorization': '用户明确要求云端使用conda Python3.15并沿用env目录',
        'cpu_model_optimizer_ema_scheduler_sampler_rng_probe': 'passed',
        'cuda_rng_runtime_probe_completed': False, 'formal_updates_added': 0,
        'cached_teacher_arrays_recomputed': False, 'final_quality_accepted': False,
    }
    assert_runtime_state_preserved(parent, result)
    _check_public_payload(result)
    return result


def migrate_runtime(parent_path, output_path, *, expected_parent_sha256, expected_step):
    """同目录原子发布且禁止覆盖；既有 latest/config 和原断点从不写入。"""
    source, target = contained_path(parent_path), contained_path(output_path)
    _require(source != target and not target.exists(), '输出须为新的项目内相对路径')
    receipt_path = target.with_suffix('.runtime.json')
    _require(not receipt_path.exists(), '旁侧收据已存在，不覆盖')
    _require(file_sha256(source) == expected_parent_sha256, '原父完整SHA256不一致')
    parent = read_checkpoint(parent_path)
    _require(type(expected_step) is int and parent['step'] == expected_step, '原父步数不符')
    current = runtime_identity()
    result = build_runtime_payload(parent, current, parent_sha256=expected_parent_sha256)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name('.' + target.name + '.' + uuid.uuid4().hex + '.tmp')
    try:
        with temporary.open('xb') as stream:
            torch.save(result, stream)
            stream.flush()
            os.fsync(stream.fileno())
        # 对尚未发布的自有.tmp直接做安全反序列化，公共read_checkpoint继续
        # 只接受正式.pt入口；不能为内部临时文件放宽公共加载路径门槛。
        saved = torch.load(temporary, map_location='cpu', weights_only=True)
        _check_public_payload(saved)
        assert_runtime_state_preserved(parent, saved)
        _require(_same(result, saved), '序列化回读改变状态')
        _require(file_sha256(source) == expected_parent_sha256, '发布前原父发生变化')
        digest = file_sha256(temporary)
        _publish_new(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)
    receipt = {'schema': SCHEMA, 'status': 'runtime_migrated_not_formally_started',
        'parent': str(parent_path), 'parent_sha256': expected_parent_sha256,
        'checkpoint': target.relative_to(PROJECT_ROOT).as_posix(), 'sha256': digest,
        'step': expected_step, 'runtime': current,
        'state_preservation': 'all_non_runtime_training_state_bitwise_equal',
        'migration_record_sha256': stable_hash(result['runtime_migration']),
        'formal_updates_added': 0, 'final_quality_accepted': False}
    with receipt_path.open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(receipt, stream, ensure_ascii=False, allow_nan=False, indent=2)
        stream.write('\n')
    return receipt


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--parent', required=True)
    parser.add_argument('--parent-sha', required=True)
    parser.add_argument('--step', required=True, type=int)
    parser.add_argument('--out', required=True)
    args = parser.parse_args(argv)
    torch.set_num_threads(2)
    print(json.dumps(migrate_runtime(args.parent, args.out,
        expected_parent_sha256=args.parent_sha, expected_step=args.step), ensure_ascii=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
