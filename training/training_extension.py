"""显式延长同步验证的完整训练日程；默认沿用原实验和TensorBoard历史。

这里只显式更改训练终点，必要时合回同源实验，沿用真实模型、EMA、优化器、
采样游标、曝光和随机状态。延长不是微调初始化，也不是教师质量验收。
"""
from __future__ import annotations

from copy import deepcopy
from contextlib import closing, ExitStack
from datetime import datetime, timezone
from types import SimpleNamespace
import math

from basics.config import config_from_dict
from utils.checkpoint import (CheckpointError, CheckpointManager, _atomic_json,
                              contained_path, file_sha256, read_checkpoint, stable_hash)


def validate_schedule_extension(settings, extension, completed):
    """恢复前核验原日程和接续点，拒绝用扩训字段悄悄改LR或伪造步数。"""
    # 固定衰减时钟仅修改停止边界，不能借用旧余弦接续段改写学习率历史。
    if settings.get('kind') == 'warmup_step':
        raise CheckpointError('固定StepLR时钟不能含余弦扩训接续段')
    if (not isinstance(extension, dict)
            or set(extension) != {'previous_settings', 'at_step', 'start_lr'}):
        raise CheckpointError('扩训日程字段无效')
    previous, step, lr = (extension[key] for key in ('previous_settings', 'at_step', 'start_lr'))
    if (not isinstance(previous, dict) or set(previous) != set(settings)
            or any(previous[key] != settings[key] for key in settings if key != 'max_steps')
            or type(step) is not int or type(previous.get('max_steps')) is not int
            or not 0 < step <= previous['max_steps'] < settings['max_steps']
            or step < settings['warmup_steps'] or completed < step
            or type(lr) not in (int, float) or not math.isfinite(lr)):
        raise CheckpointError('扩训起点、终点或原LR配置不一致')
    from training.runner import WarmupCosine
    probe = object.__new__(WarmupCosine)
    probe.settings = previous
    if probe.lr_for_update(step + 1) != lr:
        raise CheckpointError('扩训下一步LR不等于原日程实际LR')


def extend_training(parent_path, exp_name, max_steps):
    """实际预检完整原状态；省略实验名时在原目录延长，旧PT保持原字节。"""
    from scripts.experiments import experiment_directory
    from training.runner import TrainingRunner, WarmupCosine, _RunLock, inspect_prepared_data

    parent = read_checkpoint(parent_path)
    original = config_from_dict(parent['config'])
    if (original.task not in ('variance', 'unified') or original.training.async_validation
            or parent.get('validation', {}).get('status') != 'passed'
            or parent.get('progress', {}).get('microstep') != 0):
        raise ValueError('仅支持同步验证完成、位于完整更新边界的VAR或统一模型完整断点')
    if type(max_steps) is not int or max_steps <= original.training.max_steps:
        raise ValueError('新的总步数必须大于原训练终点')
    source_directory = contained_path(original.training.output_dir)
    directory = source_directory if exp_name is None else experiment_directory(exp_name)
    in_place = directory == source_directory
    if not in_place and (directory.is_relative_to(source_directory)
            or source_directory.is_relative_to(directory)):
        raise ValueError('扩训目录不能相互嵌套')
    if not in_place and directory.exists() and any(directory.iterdir()):
        raise FileExistsError('扩训目标目录必须为空；已有扩训请用scripts.train普通续训')
    # latest先固定为其已核摘要的不可变PT；持原目录锁后重新读取，防止并发训练竞态。
    if str(parent_path).endswith('.json'):
        import json
        index = json.loads(contained_path(parent_path).read_text(encoding='utf-8'))
        source = contained_path(parent_path).parent / index['checkpoint']
    else:
        source = contained_path(parent_path)
    from basics.config import PROJECT_ROOT
    source_relative = source.relative_to(PROJECT_ROOT).as_posix()
    digest = file_sha256(source)
    with ExitStack() as locks:
        for path in sorted({source_directory, directory}):
            locks.enter_context(closing(_RunLock(path)))
        if in_place:
            # 同目录扩训只能接当前latest，不能用旧步数回滚已有训练。
            import json
            latest = json.loads((source_directory / "latest.json").read_text(encoding="utf-8"))
            if latest["step"] != parent["step"] or latest["sha256"] != digest:
                raise ValueError("同目录扩训必须从当前latest完整状态接续")
        prepared = inspect_prepared_data(original)
        probe = TrainingRunner(original, prepared)
        try:
            parent = probe.manager.load(source_relative, expected_metadata=prepared.metadata,
                                        validator=probe._validate_training_payload)
            result = deepcopy(parent)
            values = original.to_dict()
            values['training'].update(max_steps=max_steps, output_dir=directory.relative_to(PROJECT_ROOT).as_posix())
            target = config_from_dict(values)
            # 调度器只持有原外层参数组，extend_to保证下一步LR逐值相同，子优化器状态不动。
            scheduler = object.__new__(WarmupCosine)
            scheduler.settings = dict(parent['scheduler']['settings'])
            scheduler.optimizer = SimpleNamespace(param_groups=result['optimizer']['param_groups'])
            scheduler.completed_steps = 0
            scheduler.load_state_dict(parent['scheduler'])
            scheduler.extend_to(max_steps)
            result['scheduler'] = scheduler.state_dict()
            result['config'] = target.to_dict()
            result['metadata']['config'] = target.to_dict()
            result['metadata']['config_hash'] = stable_hash(target.to_dict())
            result['training_extension'] = {
                'schema': 'chaosinger.training_extension.v1',
                'created_at_utc': datetime.now(timezone.utc).isoformat(),
                'source_checkpoint': source_relative, 'source_sha256': digest,
                'source_config_hash': parent['metadata']['config_hash'],
                'from_step': parent['step'], 'previous_max_steps': original.training.max_steps,
                'target_max_steps': max_steps, 'next_learning_rate': scheduler.lr_for_update(parent['step'] + 1),
                # step扩训没有新接续段，原衰减时钟和全部更新的学习率保持不变。
                'schedule_policy': ('fixed_step_clock_no_lr_restart'
                                    if scheduler.settings.get('kind') == 'warmup_step'
                                    else 'continuous_cosine_tail_no_lr_restart'),
                'original_validation_retained_for_identical_weights_and_inference': True,
                'formal_updates_added': 0, 'teacher_quality_accepted': False,
            }
            # 不重新写入验证通过，不改优化器槽、EMA或步号。原同位置验证仅是相同权重的历史证据。
            from training.acoustic_repair_migration import _same
            allowed = {'config', 'metadata', 'scheduler', 'training_extension'}
            for key in parent.keys() - allowed:
                if not _same(parent[key], result[key]):
                    raise CheckpointError('扩训意外改变原始状态：' + key)
            probe.config = target
            expected = deepcopy(prepared.metadata)
            expected.update(config=target.to_dict(), config_hash=stable_hash(target.to_dict()))
            if file_sha256(source) != digest:
                raise CheckpointError('预检期间原断点发生变化')
            saved = _publish_relocated_state(target, result, expected, probe._validate_training_payload)
            receipt = {**result['training_extension'], 'checkpoint': saved,
                       'source_unchanged': file_sha256(source) == digest,
                       'complete_state_validation': 'passed', 'formal_training_started': False}
            _atomic_json(directory / 'extension.json', receipt)
            return receipt
        finally:
            probe.distributed.close()


def _publish_relocated_state(config, payload, expected, validator):
    """持运行锁提交配置/完整PT；失败回滚指针，不裁剪任何历史PT。

    旧配置与索引以小型隐藏文件留在原目录，不另建run或复制大模型。
    正常训练后的保留策略仍由TrainingRunner负责。
    """
    import os
    import uuid
    import yaml
    from basics.config import load_config, PROJECT_ROOT
    directory = contained_path(config.training.output_dir)
    before = {name: (directory / name).read_bytes() if (directory / name).exists() else None
              for name in ('config.yaml', 'latest.json')}
    for name, content in before.items():
        if content is not None:
            import hashlib
            backup = directory / ('.' + name + '.before-' + hashlib.sha256(content).hexdigest()[:16])
            if backup.exists() and backup.read_bytes() != content:
                raise CheckpointError('历史配置备份冲突')
            if not backup.exists():
                backup.write_bytes(content)
    temporary = directory / ('.config.' + uuid.uuid4().hex + '.yaml')
    manager = CheckpointManager(config.training.output_dir,
        max(config.training.keep_checkpoints, len(list(directory.glob('step_*.pt'))) + 2),
        config.training.permanent_ckpt_start, config.training.permanent_ckpt_interval)
    try:
        with temporary.open('x', encoding='utf-8', newline='\n') as handle:
            yaml.safe_dump(config.to_dict(), handle, allow_unicode=True, sort_keys=False)
            handle.flush()
            os.fsync(handle.fileno())
        if load_config(temporary.relative_to(PROJECT_ROOT).as_posix()).to_dict() != config.to_dict():
            raise CheckpointError('延长/合并后的配置回读不一致')
        saved = manager.save(payload, expected_metadata=expected, validator=validator)
        os.replace(temporary, directory / 'config.yaml')
        return saved
    except BaseException:
        # 不回写模型或历史PT，只还原本事务开始前的两个入口文件。
        for name, content in before.items():
            path = directory / name
            if content is None:
                path.unlink(missing_ok=True)
            else:
                restore = directory / ('.restore.' + uuid.uuid4().hex)
                restore.write_bytes(content)
                os.replace(restore, path)
        raise
    finally:
        temporary.unlink(missing_ok=True)


def merge_extended_training(source_exp, target_exp):
    """把同源扩训合回原run；完整状态不变，历史事件逐SHA保留。

    两个run都必须停止并可加锁。只接受带真实扩训来源收据的完整后继，
    拒绝把两个独立模型的训练记录拼在一起。成功后移除已核验的源目录。
    """
    import json
    import shutil
    from basics.config import PROJECT_ROOT
    from scripts.experiments import experiment_directory
    from training.runner import TrainingRunner, _RunLock, inspect_prepared_data
    from training.acoustic_repair_migration import _same
    source, target = experiment_directory(source_exp), experiment_directory(target_exp)
    if source == target or source.is_relative_to(target) or target.is_relative_to(source):
        raise ValueError('合并必须是两个互不嵌套的同源实验')
    receipt = None
    with ExitStack() as locks:
        for directory in sorted((source, target)):
            locks.enter_context(closing(_RunLock(directory)))
        parent = read_checkpoint((source / 'latest.json').relative_to(PROJECT_ROOT).as_posix())
        ancestor_index = json.loads((target / 'latest.json').read_text(encoding='utf-8'))
        extension = parent.get('training_extension', {})
        if (extension.get('source_sha256') != ancestor_index['sha256']
                or extension.get('from_step') != ancestor_index['step']
                or contained_path(extension.get('source_checkpoint', '')) != target / ancestor_index['checkpoint']
                or parent['step'] < ancestor_index['step']):
            raise ValueError('仅能合并原latest直接派生的扩训，不能拼接无关训练')
        original = config_from_dict(parent['config'])
        ancestor = read_checkpoint((target / 'latest.json').relative_to(PROJECT_ROOT).as_posix())
        normalized, historical = deepcopy(parent['config']), deepcopy(ancestor['config'])
        for values in (normalized, historical):
            for key in ('output_dir', 'max_steps'):
                values['training'].pop(key)
        if (normalized != historical or original.training.async_validation
                or parent['validation'].get('status') != 'passed'
                or parent['progress']['microstep'] != 0):
            raise ValueError('同源实验的模型/目标/数据配置不同，或尚非完整同步验证断点')
        # 先检查所有目标冲突和链接；任何拒绝均发生在写入历史之前。
        files = sorted(path for path in source.rglob('*') if path.is_file())
        if any(path.is_symlink() for path in source.rglob('*')):
            raise ValueError('扩训目录中不能包含链接')
        index = json.loads((source / 'latest.json').read_text(encoding='utf-8'))
        ignored = {'.training.lock', 'config.yaml', 'latest.json', index['checkpoint']}
        copied, skipped = [], []
        for path in files:
            relative = path.relative_to(source)
            if relative.as_posix() in ignored:
                continue
            # 初始扩训副本与原父同一步，仅配置和日程不同，不制造重复步号。
            if path.parent == source and path.name.startswith(f"step_{extension['from_step']:09d}_"):
                duplicate = read_checkpoint(path.relative_to(PROJECT_ROOT).as_posix())
                if any(not _same(duplicate[key], ancestor[key]) for key in ancestor.keys() -
                       {'config', 'metadata', 'scheduler', 'training_extension'}):
                    raise CheckpointError('起点同一步的完整训练状态不同')
                skipped.append({'path': relative.as_posix(), 'sha256': file_sha256(path)})
                continue
            destination = target / relative
            digest = file_sha256(path)
            if destination.exists() and (not destination.is_file() or file_sha256(destination) != digest):
                raise FileExistsError('合并历史文件冲突：' + relative.as_posix())
            copied.append({'path': relative.as_posix(), 'sha256': digest})
        prepared = inspect_prepared_data(original)
        probe = TrainingRunner(original, prepared)
        try:
            probe.manager.load((source / 'latest.json').relative_to(PROJECT_ROOT).as_posix(),
                expected_metadata=prepared.metadata, validator=probe._validate_training_payload)
            result = deepcopy(parent)
            values = original.to_dict()
            values['training']['output_dir'] = target.relative_to(PROJECT_ROOT).as_posix()
            config = config_from_dict(values)
            result['config'] = config.to_dict()
            result['metadata']['config'] = config.to_dict()
            result['metadata']['config_hash'] = stable_hash(config.to_dict())
            result['training_extension']['run_merge'] = {
                'source_experiment': source_exp, 'target_experiment': target_exp,
                'source_checkpoint': index, 'merged_at_step': parent['step'],
                'created_at_utc': datetime.now(timezone.utc).isoformat()}
            for key in parent.keys() - {'config', 'metadata', 'training_extension'}:
                if not _same(parent[key], result[key]):
                    raise CheckpointError('合并意外改变训练状态：' + key)
            for item in copied:
                destination = target / item['path']
                destination.parent.mkdir(parents=True, exist_ok=True)
                if not destination.exists():
                    shutil.copy2(source / item['path'], destination)
                if file_sha256(destination) != item['sha256']:
                    raise CheckpointError('合并历史文件回读摘要不同')
            probe.config = config
            expected = deepcopy(prepared.metadata)
            expected.update(config=config.to_dict(), config_hash=stable_hash(config.to_dict()))
            saved = _publish_relocated_state(config, result, expected, probe._validate_training_payload)
            receipt = {'schema': 'chaosinger.training_run_merge.v1',
                **result['training_extension']['run_merge'], 'checkpoint': saved,
                'copied_history': copied, 'redundant_initial_copies': skipped,
                'state_components_equal': sorted(parent.keys() - {'config', 'metadata', 'training_extension'}),
                'source_latest_preserved': index, 'formal_updates_added': 0,
                'complete_state_validation': 'passed', 'source_removed': False}
            _atomic_json(target / 'run_merge.json', receipt)
        finally:
            probe.distributed.close()
    # 完整新PT与历史全部核验并提交后，才回收原run。只删除锁定时枚举的精确文件。
    for path in files:
        if not path.resolve().is_relative_to(source):
            raise CheckpointError('待回收历史路径逃出源实验')
        path.unlink()
    for directory in sorted((p for p in source.rglob('*') if p.is_dir()),
                            key=lambda p: len(p.parts), reverse=True):
        directory.rmdir()
    source.rmdir()
    receipt['source_removed'] = True
    _atomic_json(target / 'run_merge.json', receipt)
    return receipt
