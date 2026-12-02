"""歌声纹理的显式完整状态迁移；只准备候选，不发布正式配置或 latest。

旧配置必须先以原始字典核验摘要，再显式补齐六个关闭目标的默认值。
模型张量及全部未知根状态原样继承；本模块不读取语料、不调用 CUDA，
也不将研究更新或工程验证解释为主线质量准入。
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import json
import os
from pathlib import Path, PureWindowsPath

from basics.config import config_from_dict
from training.acoustic_repair_migration import _publish_new, _same, _validate_parent
from utils.checkpoint import CheckpointError, file_sha256, read_checkpoint, stable_hash


SCHEMA = 'chaosinger.singing_texture.objective_migration.v1'
MIGRATION_ROOT = 'singing_texture_migration'
ROOT = Path('test/artifacts/acoustic_noise_repair_20261128_v1/singing_texture_upgrade_v1')
LOSS_DEFAULTS = {
    'singing_texture': 0.,
    'flow_singing_texture': 0.,
    'singing_texture_frequency_hz': 5000.,
    'singing_texture_window_frames': 9,
    'singing_texture_start_step': 0,
    'singing_texture_warmup_steps': 64,
}


def require(condition, message):
    """所有拒绝均使用项目的 checkpoint 异常，便于主线保留失败证据。"""
    if not condition:
        raise CheckpointError('歌声纹理迁移拒绝：' + message)


def relative_path(value):
    """保留相对路径，同时阻止绝对路径、父目录和符号链接越界。"""
    path = Path(value)
    require(not path.is_absolute() and not PureWindowsPath(str(value)).drive
            and '..' not in path.parts, '路径必须相对项目根目录')
    require(path.resolve().is_relative_to(Path.cwd().resolve()), '路径解析后离开项目')
    return path


def evidence_path(value):
    """本侧项只允许写入授权证据根下 migration_ 开头的文件或目录。"""
    path = relative_path(value)
    require(path.is_relative_to(ROOT), '输出不在本候选证据根内')
    parts = path.relative_to(ROOT).parts
    require(bool(parts) and parts[0].startswith('migration_'), '输出必须以 migration_ 开头')
    return path


def candidate_fields(step):
    """同父候选固定为粗谱/Flow 各 .03，完整继承原目标的全部字段。"""
    require(type(step) is int and step > 0, '候选起点必须为已提交父的正整数步数')
    return {**LOSS_DEFAULTS, 'singing_texture': .03, 'flow_singing_texture': .03,
            'singing_texture_start_step': step}


def normalized_config(parent):
    """先验旧 raw/hash，再补默认；绝不删除新字段以绕过恢复合同。

    仅接受主线已登记的六字段默认值。任何其它默认化或旧字段变化都会
    拒绝，避免顺便迁移配置；原生配置若尚未接入六字段也不会假装成功。
    """
    require(isinstance(parent, dict) and isinstance(parent.get('config'), dict)
            and isinstance(parent.get('metadata'), dict), '父配置或元信息缺失')
    raw, metadata = parent['config'], parent['metadata']
    require(_same(raw, metadata.get('config')), '原始根配置与 metadata.config 不一致')
    require(metadata.get('config_hash') == stable_hash(raw), '原始配置摘要不一致')
    require(isinstance(raw.get('loss'), dict), '父 loss 配置缺失')
    expected = deepcopy(raw)
    for name, default in LOSS_DEFAULTS.items():
        expected['loss'].setdefault(name, default)
    try:
        canonical = config_from_dict(raw).to_dict()
    except (TypeError, ValueError) as error:
        raise CheckpointError('歌声纹理迁移拒绝：原生配置不能解释父配置：' + str(error)) from error
    require(_same(expected, canonical), '规范化改变了六个新增默认字段以外的配置')
    return expected


def validate_texture_parent(parent):
    """沿用已有完整 CPU 组件校验；先验 raw/hash，且继承旧迁移根。"""
    normalized = normalized_config(parent)
    _validate_parent(parent, allow_previous_objective_migration=True)
    require(MIGRATION_ROOT not in parent, '已经存在本目标迁移，不允许重复采用')
    require(all(normalized['loss'][key] == value for key, value in LOSS_DEFAULTS.items()),
            '父的六个新字段必须保持关闭目标的原始默认')
    loss = normalized['loss']
    require(loss['flow_velocity_terminal'] == .2 and loss['flow_velocity_terminal_revision'] == 2,
            '父必须保持当前 .2/revision2 的速度终点目标')
    require(loss['flow'] > 0., '父必须保留原 Flow 主目标')
    return normalized


def pending_validation(parent):
    """新目标不能沿用旧权重的验证通过声明，也不能继承旧异步验证任务。"""
    return {'status': 'pending', 'mode': 'async', 'reason': 'not_scheduled', 'snapshot': None,
            **{key: parent['progress'][key] for key in ('step', 'microstep', 'seen_microbatches')}}


def _migration_record(parent, parent_sha256, normalized):
    """同时登记 raw、规范化默认和候选三种身份，保留可审查的迁移边界。"""
    config = deepcopy(normalized)
    config['loss'].update(candidate_fields(parent['step']))
    return {'schema': SCHEMA, 'status': 'prepared_pending_mainline_quality_admission',
            'parent_sha256': parent_sha256, 'old_config': deepcopy(parent['config']),
            'old_config_hash': parent['metadata']['config_hash'],
            'normalized_default_config_hash': stable_hash(normalized),
            'new_config_hash': stable_hash(config), 'defaults': deepcopy(LOSS_DEFAULTS),
            'defaults_added': [key for key in LOSS_DEFAULTS if key not in parent['config']['loss']],
            'candidate': candidate_fields(parent['step']),
            'previous_validation': deepcopy(parent['validation']),
            'inherited_root_keys': sorted(parent),
            'inherited_migration_roots': sorted(key for key in parent if 'migration' in key),
            'formal_updates_added': 0, 'research_updates_adopted': 0,
            'latest_updated': False, 'formal_config_written': False,
            'final_quality_accepted': False}


def assert_state_preserved(parent, result):
    """穷举全部根键和元信息，未知根及未变化的旧迁移根同样受保护。"""
    normalized = normalized_config(parent)
    require(set(result) == set(parent) | {MIGRATION_ROOT}, '根状态意外增删')
    for key in parent:
        if key not in ('config', 'metadata', 'validation'):
            require(_same(parent[key], result[key]), '训练状态发生变化：' + key)
    old = {key: value for key, value in parent['metadata'].items() if key not in ('config', 'config_hash')}
    new = {key: value for key, value in result['metadata'].items() if key not in ('config', 'config_hash')}
    require(_same(old, new), '身份、数据、运行环境或其它元信息发生变化')
    expected = deepcopy(normalized)
    expected['loss'].update(candidate_fields(parent['step']))
    require(_same(expected, result['config']), '六个新增 loss 字段以外的配置发生变化')
    require(_same(expected, result['metadata'].get('config'))
            and result['metadata'].get('config_hash') == stable_hash(expected), '新配置摘要不一致')
    require(_same(pending_validation(parent), result['validation']), '新目标验证状态未明确置为待验证')
    receipt = result[MIGRATION_ROOT]
    require(isinstance(receipt, dict), '新增迁移记录缺失')
    digest = receipt.get('parent_sha256')
    require(isinstance(digest, str) and len(digest) == 64
            and all(char in '0123456789abcdef' for char in digest), '父 SHA256 格式错误')
    require(_same(receipt, _migration_record(parent, digest, normalized)), '新增迁移记录与实际增量不符')


def build_texture_payload(parent, *, parent_sha256):
    """构造完整候选副本；不启动训练、不读正式 latest、不处理质量放行。"""
    require(isinstance(parent_sha256, str) and len(parent_sha256) == 64
            and all(char in '0123456789abcdef' for char in parent_sha256), '父 SHA256 格式错误')
    normalized = validate_texture_parent(parent)
    result = deepcopy(parent)
    result['config'] = deepcopy(normalized)
    result['config']['loss'].update(candidate_fields(parent['step']))
    result['metadata']['config'] = deepcopy(result['config'])
    result['metadata']['config_hash'] = stable_hash(result['config'])
    result['validation'] = pending_validation(parent)
    result[MIGRATION_ROOT] = _migration_record(parent, parent_sha256, normalized)
    assert_state_preserved(parent, result)
    return result


def prepare_texture_migration(parent_path, output_path, *, expected_parent_sha256, expected_step):
    """只写授权研究证据目录的新副本；持久化回读后发布，绝不切正式入口。"""
    import torch

    source, target = relative_path(parent_path), evidence_path(output_path)
    require(source.suffix == '.pt' and '.partial' not in source.name, '必须指定已提交的完整 .pt 父')
    require(target.suffix == '.pt', '输出必须为 .pt')
    temporary = target.with_suffix('.partial.pt')
    require(not target.exists() and not temporary.exists(), '不覆盖已有候选或未完成写入')
    require(file_sha256(source) == expected_parent_sha256, '实际父文件 SHA256 不匹配')
    parent = read_checkpoint(source)
    require(type(expected_step) is int and parent['step'] == expected_step, '父提交步数不匹配')
    require(file_sha256(source) == expected_parent_sha256, '读取过程中父文件发生变化')
    result = build_texture_payload(parent, parent_sha256=expected_parent_sha256)
    target.parent.mkdir(parents=True, exist_ok=True)
    with temporary.open('xb') as handle:
        torch.save(result, handle)
        handle.flush()
        os.fsync(handle.fileno())
    reread = read_checkpoint(temporary)
    require(_same(result, reread), '候选完整状态回读不一致')
    assert_state_preserved(parent, reread)
    _publish_new(temporary, target)
    # POSIX 的无覆盖发布使用硬链接，成功后清除本侧项自己创建的临时链接。
    if temporary.exists():
        temporary.unlink()
    return {'schema': SCHEMA, 'status': 'prepared_pending_mainline_quality_admission',
            'parent': source.as_posix(), 'parent_sha256': expected_parent_sha256,
            'checkpoint': target.as_posix(), 'sha256': file_sha256(target), 'step': expected_step,
            'migration': deepcopy(result[MIGRATION_ROOT]), 'latest_updated': False,
            'formal_config_written': False, 'formal_updates_added': 0,
            'research_updates_adopted': 0, 'final_quality_accepted': False}


def main(argv=None):
    """主线可在合法保存点按显式 SHA/step 准备副本；本命令没有安装选项。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--parent', required=True)
    parser.add_argument('--parent-sha', required=True)
    parser.add_argument('--expected-step', type=int, required=True)
    parser.add_argument('--out', required=True)
    args = parser.parse_args(argv)
    record = prepare_texture_migration(args.parent, args.out,
        expected_parent_sha256=args.parent_sha, expected_step=args.expected_step)
    print(json.dumps(record, ensure_ascii=False, allow_nan=False, indent=2))
    return record


if __name__ == '__main__':
    main()
