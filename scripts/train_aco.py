"""单卡 BF16 ACO 连续训练。两段共用最终 VAR 教师，切换索引时继续完整 ACO 状态。"""
import argparse
import gc
import json
import math
import os
from pathlib import Path
import subprocess
import sys

import torch

from basics.cache_layout import cache_manifest_path
from basics.config import PROJECT_ROOT, config_fingerprint, load_config
from basics.contract import require_contract
from training.aco_fast import FastAcousticTrainer, _backend as backend, execution_identity, require_fast_device
from training.runner import Trainer, _training_identity, require_training_gates
from training.transfer import configure_stage, stage_window
from utils.checkpoint import file_sha256, read_checkpoint, resolve_checkpoint_reference, stable_hash


STAGES = ('pretrain', 'finetune')
CHECKPOINTS = Path('work/checkpoints')


def _committed(directory, step):
    """验签提交索引，固定到本阶段的真实 PT。后续配置和交接都不保存可变的 latest。"""
    index = directory / 'latest.json'
    if not index.is_file():
        raise RuntimeError(f'缺少已提交的 {index.as_posix()}')
    source, digest = resolve_checkpoint_reference(index)
    record = json.loads(index.read_bytes())
    if (source.parent != PROJECT_ROOT / directory or record['checkpoint'] != source.name
            or record['sha256'] != digest or record['step'] != step):
        raise RuntimeError(f'{index.as_posix()} 未指向本阶段第 {step} 步的已提交权重')
    return source.relative_to(PROJECT_ROOT).as_posix(), digest


def _teacher(end):
    """预检与正式入口共用。Trainer 还会读取 PT 核对任务、阶段、配置、完整 ID 表和 EMA。"""
    directory = CHECKPOINTS / 'variance' / 'finetune'
    source, digest = _committed(directory, end)
    approval = json.loads((directory / 'accepted.json').read_bytes())
    if approval.get('accepted') is not True or approval.get('sha256') != digest:
        raise RuntimeError(f'第 {end} 步 VAR 终点未通过 accepted.json 验收或 SHA256 不符')
    return source, digest


def _config(stage):
    return configure_stage(load_config('configs/acoustic.yaml'), stage, use_ema=False)


def _resume(cfg, from_dense, *, check=False):
    """仅允许在指定阶段的两端之间切换。普通/紧凑源码身份及完整恢复事务交给 Trainer。"""
    latest = Path(cfg.training.output_dir) / 'latest.json'
    if not latest.is_file():
        if from_dense:
            raise ValueError(f'--from-dense 需要本阶段已提交的 {latest.as_posix()}')
        return None
    if from_dense or check:
        step = json.loads(latest.read_bytes()).get('step')
        window = stage_window(cfg.training)
        if type(step) is not int or not window.stage_start <= step <= window.stage_end:
            raise ValueError(f'{latest.as_posix()} 的累计步数不属于本阶段')
        if from_dense and not window.stage_start < step < window.stage_end:
            raise ValueError('--from-dense 需要本阶段已更新且尚未结束的普通断点')
        # 正式恢复由 Trainer 完整读验一次。只读预检没有 Trainer，须自行核对提交摘要。
        if check:
            _committed(latest.parent, step)
    return latest.as_posix()


def completed(stage, *, expected_samples=None, allow_dense_parent=False):
    """只交接已发布且通过全量 EMA 验证的阶段终点，返回固定的项目相对 PT 路径。"""
    cfg = _config(stage)
    plan = cfg.training
    window = stage_window(plan)
    if stage == 'finetune':
        plan.init_checkpoint, parent_sha = _committed(CHECKPOINTS / 'acoustic/pretrain', window.stage_start)
    end, updates = window.stage_end, window.stage_updates
    plan.variance_checkpoint, teacher_sha = _teacher(plan.max_steps)
    directory = Path(plan.output_dir)
    source, digest = _committed(directory, end)
    final = Path('artifacts/weights/acoustic') / stage / f'step_{end:09d}_{digest[:16]}.pt'
    if not final.is_file() or file_sha256(final) != digest:
        raise RuntimeError(f'ACO {stage} 成品缺失或与终点摘要不符')

    record = json.loads((directory / 'run.json').read_bytes())
    payload = read_checkpoint(source)
    require_contract(payload.get('state_contract'))
    # 原阶段切换会保留普通 run.json。新提交的终点仍须绑定当前紧凑执行源码。
    # 仅恢复已有精调时，才允许其已完成的预训练父权重来自同源码普通 Trainer。
    identity = payload['source_identity']
    if identity != execution_identity() and not (
            allow_dense_parent and stage == 'pretrain' and identity == record['source_identity'] == _training_identity()):
        raise RuntimeError(f'ACO {stage} 终点执行源码身份不符')
    if (payload['task'] != 'acoustic' or payload['training_state_version'] != 3 or payload['world_size'] != 1
            or record['schema_version'] != 3 or record['state_contract'] != payload['state_contract']
            or payload['config'] != cfg.to_dict() or payload['config_hash'] != config_fingerprint(cfg)
            or any(payload[key] != record[key] for key in ('config', 'config_hash', 'tables', 'data_identity'))
            or any(type(payload[key]) is not int for key in ('accumulation', 'microbatch', 'ema_updates'))
            or payload['step'] != end or payload['accumulation'] != plan.accumulate_grad_batches
            or payload['microbatch'] != end * plan.accumulate_grad_batches
            or payload['ema_updates'] != end // plan.ema_update_every
            or payload['schedule']['completed_steps'] != end
            or len(payload['rank_states']) != 1 or payload['rank_states'][0]['rank'] != 0
            or payload['rank_states'][0]['sampler']['consumed_batches'] != updates * plan.accumulate_grad_batches):
        raise RuntimeError(f'ACO {stage} 终点配置、数据或更新时钟不符')
    Trainer._validate_weights(payload['ema'], payload['model'], 'ACO 终点 EMA')
    teacher = payload.get('teacher_identity') or {}
    if (teacher.get('path') != plan.variance_checkpoint or teacher.get('sha256') != teacher_sha
            or teacher.get('dataset_stage') != 'finetune' or teacher.get('weights') != 'ema'
            or teacher.get('tables_hash') != stable_hash(payload['tables'])):
        raise RuntimeError(f'ACO {stage} 终点未绑定已验收的最终 VAR EMA')
    init = payload['initialization']
    if stage == 'pretrain':
        if init is not None:
            raise RuntimeError('ACO 预训练终点混入跨阶段初始化')
    elif (not isinstance(init, dict) or init.get('source') != plan.init_checkpoint or init.get('source_sha256') != parent_sha
          or init.get('source_step') != window.stage_start or init.get('initial_global_step') != window.stage_start
          or init.get('weights') != 'model' or init.get('kind') != 'dataset_switch' or init.get('reset') != ['sampler']):
        raise RuntimeError('ACO 精调未接续当前预训练终点的完整状态')

    validation = json.loads((directory / 'validation_latest.json').read_bytes())
    samples, losses = validation['samples'], validation['losses']
    if (validation['schema_version'] != 3 or validation['step'] != end or validation['weights'] != 'ema'
            or validation['physical_metrics'].get('prediction_waveform_available') is not True
            or not isinstance(validation['physical_samples'], list) or 'total' not in losses
            or any(type(value) not in (int, float) or not math.isfinite(value) for value in losses.values())
            or type(samples) is not int or samples <= 0 or len(validation['physical_samples']) != samples
            or (expected_samples is not None and samples != expected_samples)):
        raise RuntimeError(f'ACO {stage} 终点全量 EMA 验证不完整')
    print('ACO 终点已核验', stage, end, digest, samples, flush=True)
    return source


def _check(stages, from_dense):
    """只探测设备、核对门禁、阶段索引和教师摘要，不构造 Trainer 或反序列化权重。"""
    device = torch.device('cuda', int(os.environ.get('LOCAL_RANK', '0')))
    missing = []
    for stage in stages:
        cfg = _config(stage)
        if stage == stages[0]:
            require_fast_device(device, cfg.model.hidden_size)
        plan = cfg.training
        window = stage_window(plan)
        manifest = cache_manifest_path(plan.prepared_dir, stage)
        if not manifest.is_file():
            missing.append(manifest.as_posix())
        resume = None
        try:
            resume = _resume(cfg, from_dense and stage == stages[0], check=True)
            plan.variance_checkpoint, _ = _teacher(plan.max_steps)
            # both 从空目录启动时，父权重由第一段产生。单独精调必须已经有父权重。
            if stage == 'finetune' and stage == stages[0]:
                plan.init_checkpoint, _ = _committed(CHECKPOINTS / 'acoustic/pretrain', window.stage_start)
        except (OSError, ValueError, RuntimeError) as error:
            missing.append(str(error))
        print(json.dumps({'stage': stage, 'start': window.stage_start, 'end': window.stage_end,
            'updates': window.stage_updates, 'backend': backend(), 'width': cfg.model.hidden_size,
            'validate_every': plan.validate_every, 'save_every': plan.save_every,
            'manifest': manifest.as_posix(), 'exists': manifest.is_file(), 'output': plan.output_dir,
            'variance_checkpoint': plan.variance_checkpoint, 'init_checkpoint': plan.init_checkpoint,
            'resume': resume}, ensure_ascii=False), flush=True)
    try:
        require_training_gates()
    except RuntimeError as error:
        missing.append(str(error))
    if missing:
        raise ValueError('正式启动条件缺失：' + '；'.join(missing))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', required=True, choices=(*STAGES, 'both'))
    parser.add_argument('--from-dense', action='store_true', help='从本阶段普通断点切换，both 仅切换预训练')
    parser.add_argument('--check', action='store_true', help='只检查设备、门禁、索引和已验收教师，不启动训练')
    args = parser.parse_args(argv)
    if Path.cwd().resolve() != PROJECT_ROOT:
        parser.error('请从项目根运行')
    if int(os.environ.get('WORLD_SIZE', '1')) != 1:
        parser.error('紧凑 ACO 仅支持单卡训练')
    stage = args.stage
    if args.check:
        try:
            _check(STAGES if stage == 'both' else (stage,), args.from_dense)
        except (ValueError, RuntimeError) as error:
            parser.error(str(error))
        return
    require_training_gates()
    if stage == 'both':
        # 每段独立进程释放显存。子进程只有在终点验收通过后才会成功退出。
        for current in STAGES:
            extra = ['--from-dense'] if current == 'pretrain' and args.from_dense else []
            subprocess.run([sys.executable, '-B', '-u', '-m', 'scripts.train_aco',
                            '--stage', current, *extra], check=True)
        return

    cfg = _config(stage)
    try:
        resume = _resume(cfg, args.from_dense)
    except ValueError as error:
        parser.error(str(error))
    if stage == 'finetune':
        cfg.training.init_checkpoint = completed('pretrain', allow_dense_parent=resume is not None)
    cfg.training.variance_checkpoint, _ = _teacher(cfg.training.max_steps)
    manifest = cache_manifest_path(cfg.training.prepared_dir, stage).as_posix()
    trainer = FastAcousticTrainer(cfg, manifest, resume=resume, from_dense=args.from_dense,
        resume_explicit_fields={'dataset_stage', 'init_checkpoint', 'init_use_ema'})
    try:
        samples = len(trainer.valid)
        print('开始 ACO', stage, trainer.global_step, trainer.window.stage_end,
              '阶段总更新', trainer.window.stage_updates, flush=True)
        gc.collect()
        gc.freeze()
        print(json.dumps(trainer.run(), ensure_ascii=False), flush=True)
    finally:
        gc.unfreeze()
        trainer.close()
    del trainer
    gc.collect()
    completed(stage, expected_samples=samples)


if __name__ == '__main__':
    main()
