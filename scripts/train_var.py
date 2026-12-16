"""正式 VAR 单卡连续训练。切换数据索引时继续完整训练状态。"""
import argparse
import gc
import json
from pathlib import Path
import math
import subprocess
import sys

from basics.config import load_config, PROJECT_ROOT, config_fingerprint
from basics.cache_layout import cache_manifest_path
from training.transfer import configure_stage, stage_window
from training.var_fast import FastVarianceTrainer, execution_identity, require_fast_device
from training.var_kernels import backend
import torch
from training.runner import _training_identity, require_training_gates
from utils.checkpoint import read_checkpoint, file_sha256, resolve_checkpoint_reference


def completed(stage, *, allow_dense_parent=False):
    """必须已有全量 EMA 评估、终点完备断点和同摘要的最终产物。"""
    directory = Path('work/checkpoints/variance') / stage
    index = directory / 'latest.json'
    source, digest = resolve_checkpoint_reference(index)
    payload = read_checkpoint(index)
    cfg = load_config('configs/variance.yaml')
    parent = None
    if stage == 'finetune':
        # 必须指向已验收的预训练终点实际文件，不能只靠目录和阶段名推断来源。
        parent_path, parent_hash = resolve_checkpoint_reference(directory.parent / 'pretrain/latest.json')
        parent = parent_path.relative_to(PROJECT_ROOT).as_posix()
        init = payload.get('initialization') or {}
        if (init.get('source_step') != stage_window(cfg.training).stage_end or init.get('weights') != 'model'
                or init.get('kind') != 'dataset_switch' or init.get('reset') != ['sampler']
                or init.get('source') != parent or init.get('source_sha256') != parent_hash):
            raise RuntimeError('精调未接续当前预训练终点的完整状态')
    configure_stage(cfg, stage, init_checkpoint=parent)
    plan = cfg.training
    window = stage_window(plan)
    n, updates = window.stage_end, window.stage_updates
    final = Path('artifacts/weights/variance') / stage / f'step_{n:09d}_{digest[:16]}.pt'
    validation = json.loads((directory / 'validation_latest.json').read_bytes())
    record = json.loads((directory / 'run.json').read_bytes())
    # 普通精调已经交接过时，其预训练父断点可能仍是普通执行身份。
    # 只允许该父断点沿用当前源码的普通身份，子断点仍须按自身执行路径严格恢复。
    identity = payload['source_identity']
    if identity != execution_identity() and not (
            allow_dense_parent and stage == 'pretrain' and identity == record['source_identity'] == _training_identity()):
        raise RuntimeError('VAR 终点执行源码身份不符：' + stage)
    if (source.parent != directory.resolve() or not final.is_file() or file_sha256(final) != digest
            or payload['config_hash'] != record['config_hash'] or payload['config_hash'] != config_fingerprint(cfg)
            or payload['config'] != cfg.to_dict() or record['config'] != payload['config']
            or payload['data_identity'] != record['data_identity']
            or payload['config']['training']['dataset_stage'] != stage
            or payload['task'] != 'variance' or payload['step'] != n
            or payload['microbatch'] != n * plan.accumulate_grad_batches
            or payload['ema_updates'] != n // plan.ema_update_every
            or payload['schedule']['completed_steps'] != n
            or payload['rank_states'][0]['sampler']['consumed_batches'] != updates * plan.accumulate_grad_batches
            or validation['step'] != n or validation['weights'] != 'ema'
            or not math.isfinite(validation['losses']['total'])
            or type(validation['samples']) is not int or validation['samples'] <= 0 or len(validation['physical_samples']) != validation['samples']):
        raise RuntimeError('VAR 阶段终点未通过验收：' + stage)
    print('终点已核验', stage, n, digest, validation['samples'], flush=True)
    return source.relative_to(PROJECT_ROOT).as_posix()


def main(argv=None):
    parser = argparse.ArgumentParser(description='单卡 BF16 VAR 紧凑训练')
    parser.add_argument('--stage', required=True, choices=('pretrain', 'finetune', 'both'))
    parser.add_argument('--from-dense', action='store_true', help='首个加速进程从当前阶段普通断点严格恢复')
    parser.add_argument('--check', action='store_true', help='只核对设备、索引路径、日程和门禁，不加载数据或写断点')
    args = parser.parse_args(argv)
    if Path.cwd().resolve() != PROJECT_ROOT:
        parser.error('请从项目根运行')
    if args.check:
        cfg = load_config('configs/variance.yaml')
        require_fast_device(torch.device('cuda', torch.cuda.current_device() if torch.cuda.is_available() else 0),
                            cfg.model.hidden_size)
        stages = ('pretrain', 'finetune') if args.stage == 'both' else (args.stage,)
        missing = []
        for stage in stages:
            configure_stage(cfg, stage)
            t = cfg.training
            window = stage_window(t)
            path = cache_manifest_path(t.prepared_dir, stage)
            if not path.is_file():
                missing.append(path.as_posix())
            print(json.dumps({'stage': stage, 'start': window.stage_start, 'end': window.stage_end,
                'updates': window.stage_updates, 'backend': backend(), 'width': cfg.model.hidden_size,
                'manifest': path.as_posix(), 'exists': path.is_file(), 'output': t.output_dir},
                ensure_ascii=False), flush=True)
        try:
            require_training_gates()
        except RuntimeError as error:
            missing.append(str(error))
        if missing:
            parser.error('正式启动条件缺失：' + '；'.join(missing))
        return
    require_training_gates()
    if args.stage == 'both':
        for stage in ('pretrain', 'finetune'):
            extra = ['--from-dense'] if stage == 'pretrain' and args.from_dense else []
            subprocess.run([sys.executable, '-B', '-u', '-m', 'scripts.train_var',
                            '--stage', stage, *extra], check=True)
        return
    cfg = load_config('configs/variance.yaml')
    stage = args.stage
    latest = Path('work/checkpoints/variance') / stage / 'latest.json'
    if args.from_dense and not latest.is_file():
        parser.error('--from-dense 需要当前阶段已提交的普通 latest.json')
    resume = latest.as_posix() if latest.is_file() else None
    parent = completed('pretrain', allow_dense_parent=resume is not None) if stage == 'finetune' else None
    configure_stage(cfg, stage, init_checkpoint=parent, use_ema=False)
    manifest = cache_manifest_path(cfg.training.prepared_dir, stage).as_posix()
    trainer = FastVarianceTrainer(cfg, manifest, resume=resume, from_dense=args.from_dense,
        resume_explicit_fields={'dataset_stage', 'init_checkpoint', 'init_use_ema'})
    print('开始', stage, trainer.global_step, trainer.window.stage_end, '阶段总更新', trainer.window.stage_updates, flush=True)
    # 排除常驻的索引和元数据，避免每次分代回收重新扫描整份语料清单。
    try:
        gc.collect()
        gc.freeze()
        print(json.dumps(trainer.run(), ensure_ascii=False), flush=True)
    finally:
        gc.unfreeze()
        trainer.close()
    del trainer
    gc.collect()
    completed(stage)


if __name__ == '__main__':
    main()
