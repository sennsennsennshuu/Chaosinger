"""同一正式结构、固定合成批次的有界训练性能对照，不启动正式数据长训。

可用 --source-root 指向修改前的冻结源码；模型、损失、优化器、EMA 均来自
选定版本。计时含真实前后向、Muon/AdamW 和 EMA，排除加载、保存及编译预热。
小批工程结果不能替代 RTX5090 上 48 句 / 50000 帧的正式吞吐验收。
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import statistics
import sys
import time
from types import SimpleNamespace


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-root', default='.')
    parser.add_argument('--output', required=True)
    parser.add_argument('--task', choices=('variance', 'acoustic'), required=True)
    parser.add_argument('--frames', type=int, default=96)
    parser.add_argument('--batch-size', type=int, default=2)
    parser.add_argument('--warmup', type=int, default=2)
    parser.add_argument('--steps', type=int, default=5)
    parser.add_argument('--checkpoint', choices=('true', 'false', 'flow_only'), default='true')
    parser.add_argument('--compile', action='store_true')
    parser.add_argument('--packed', action='store_true', help='使用正式 VAR 或 ACO 紧凑前向与动态重算')
    parser.add_argument('--mixed-lengths', action='store_true', help='构造从整句到四分之一句的等差长度批次')
    args = parser.parse_args(argv)
    if args.packed and args.compile:
        parser.error('紧凑执行与 compile 不能同时开启')
    if args.mixed_lengths and args.frames < (176 if args.task == 'acoustic' else 16):
        parser.error('变长批次的最短句必须容纳训练窗口')
    root = Path('.').resolve()
    source = (root / args.source_root).resolve()
    if not source.is_relative_to(root):
        parser.error('基线源码必须属于当前工程')
    sys.path.insert(0, str(source))
    import faulthandler
    faulthandler.dump_traceback_later(45, repeat=True)
    print("benchmark: importing torch", flush=True)
    import torch
    from basics.config import load_config
    from modules.neural.split import AcousticSinger, VarianceSinger
    from modules.neural.acoustic_waveform import FrozenVocoder
    from training.optimizers import build_optimizer
    from training.runner import Trainer, _TrainingGraph
    from test.test_v3_coupled_endpoint import example
    from utils.checkpoint import cpu_tree

    if not torch.cuda.is_available():
        raise RuntimeError('性能对照必须使用真实 CUDA，禁止用 CPU 耗时替代 GPU')
    torch.set_num_threads(2)
    torch.manual_seed(20261209)
    torch.cuda.manual_seed_all(20261209)
    print("benchmark: loading config", flush=True)
    config = load_config()
    config.task = args.task
    config.model.gradient_checkpointing = {'true': True, 'false': False}.get(args.checkpoint, args.checkpoint)
    t = config.training
    t.teacher_hold_steps = 100000
    t.precision = 'bf16'
    t.compile = args.compile
    # 两边使用同一完整物理损失日程；不靠跳过波形或降低积分步数制造提速。
    device = torch.device('cuda:0')
    before_precision = torch.get_float32_matmul_precision()
    if hasattr(t, 'float32_matmul_precision'):
        torch.set_float32_matmul_precision(t.float32_matmul_precision)
    cls = VarianceSinger if args.task == 'variance' else AcousticSinger
    print("benchmark: constructing model", flush=True)
    model = cls(config, 500, 20, 3).to(device).train()
    # 两版旧夹具的批量接口不同，独立生成每句完整音频，禁止拼接时间轴。
    import inspect
    if 'batch_size' in inspect.signature(example).parameters:
        batch = example(config, device, frames=args.frames, batch_size=args.batch_size)
    else:
        rows = [example(config, device, frames=args.frames) for _ in range(args.batch_size)]
        batch = {k: torch.cat([row[k] for row in rows], dim=0) for k in rows[0]}
    batch.update(token_durations=torch.zeros_like(batch['tokens'], dtype=torch.float32),
        macro_env=torch.zeros(args.batch_size, args.frames, 12, device=device),
        oral_polarity=torch.zeros(args.batch_size, args.frames, 4, device=device, dtype=torch.long),
        oral_polarity_weight=torch.ones(args.batch_size, args.frames, 4, device=device))
    if args.mixed_lengths:
        # 两种执行模式读取完全一致的音素和帧长；每条有效句仍含全部四个音素。
        frames = torch.linspace(args.frames, args.frames // 4, args.batch_size, device=device).long()[:, None]
        index = torch.arange(args.frames, device=device)[None]
        batch['frame_mask'] = index < frames
        batch['mel2ph'] = (index * 4 // frames + 1).clamp_max(4)
        batch['note_phase'] = (index / frames).clamp_max(1.)
        batch['phone_phase'] = (index * 4 / frames) % 1.
        batch['note_duration'] = (frames * config.audio['hop_size'] / config.audio['sample_rate']).expand_as(batch['f0'])
        batch['state_weight'] *= batch['frame_mask'][..., None]
    batch['token_durations'].scatter_add_(1, batch['mel2ph'] - 1, batch['frame_mask'].float())
    owner = SimpleNamespace(model=model, config=config, device=device, teacher_device=device,
        rank=0, distributed=False, step=20000, microbatch=0, teacher=None, vocoder=None)
    for name in ('_agree', '_objectives', 'condition'):
        setattr(owner, name, getattr(Trainer, name).__get__(owner))
    if args.task == 'acoustic':
        owner.teacher = VarianceSinger(config, 500, 20, 3).to(device).eval().requires_grad_(False)
        owner.vocoder = FrozenVocoder(root / config.vocoder_checkpoint).to(device)
    owner.graph = _TrainingGraph(owner)
    owner.wrapped = owner.graph
    # 与正式入口一致：只包装训练 callable，不替换图中的原模型及其参数键。
    if hasattr(Trainer, '_configure_training_execution'):
        Trainer._configure_training_execution(owner)
    elif args.compile:
        raise RuntimeError('冻结基线尚无正式 compile 入口，不能以另一路径冒充')
    if args.packed and args.task == 'acoustic':
        from training.aco_fast import install_execution
        install_execution(owner)
    elif args.packed:
        from training.var_fast import FastVarianceTrainer, activation_factor
        owner.factor = activation_factor(config.model, device)
        owner._model_forward = FastVarianceTrainer._compact.__get__(owner)
    print("benchmark: constructing optimizer/EMA", flush=True)
    optimizer = build_optimizer(model, config)
    owner.ema_device = device if getattr(t, 'ema_device', 'cpu') in ('auto', 'cuda') else torch.device('cpu')
    owner.ema = {k: v.detach().to(owner.ema_device, copy=True) for k, v in model.state_dict().items()}
    owner.ema_updates = 0
    if hasattr(Trainer, '_initialize_ema_groups'):
        Trainer._initialize_ema_groups(owner)
    times, peaks = [], []
    loss_value = None
    for index in range(args.warmup + args.steps):
        gc.collect()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        with torch.autocast('cuda', dtype=torch.bfloat16):
            terms, _ = Trainer.loss(owner, batch)
        terms['total'].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        owner.step += 1
        owner.microbatch += 1
        if hasattr(Trainer, '_update_ema'):
            Trainer._update_ema(owner)
        else:
            owner.ema_updates += 1
            with torch.no_grad():
                for name, value in model.state_dict().items():
                    if value.is_floating_point():
                        owner.ema[name].lerp_(value.detach().cpu(), 1. - t.ema_decay)
                    else:
                        owner.ema[name].copy_(value.detach().cpu())
        torch.cuda.synchronize()
        elapsed = (time.perf_counter() - started) * 1000.
        loss_value = float(terms['total'].detach())
        owner.graph.last_output = None
        del terms
        if index >= args.warmup:
            times.append(elapsed)
            peaks.append({'allocated': torch.cuda.max_memory_allocated(), 'reserved': torch.cuda.max_memory_reserved()})
        print(json.dumps({'iteration': index, 'warmup': index < args.warmup,
            'milliseconds': elapsed, 'loss': loss_value}), flush=True)
    files = {p.relative_to(source).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for folder in ('basics', 'modules', 'training') for p in (source / folder).rglob('*.py')}
    report = {'schema_version': 3, 'kind': 'bounded_formal_model_engineering_benchmark',
        'source_root': args.source_root, 'source_files': files, 'task': args.task,
        'device': torch.cuda.get_device_name(device), 'torch': torch.__version__,
        'precision': 'bf16', 'batch_size': args.batch_size, 'frames_per_phrase': args.frames,
        'packed': args.packed, 'effective_frames': int(batch['frame_mask'].sum()),
        'parameters': sum(p.numel() for p in model.parameters()), 'waveform_samples': t.waveform_samples,
        'flow_endpoint_samples': t.flow_endpoint_samples, 'flow_steps': config.model.flow_steps,
        'gradient_checkpointing': config.model.gradient_checkpointing, 'compile': args.compile,
        'ema_device': str(owner.ema_device), 'ema_update_every': getattr(t, 'ema_update_every', 1),
        'float32_matmul_precision': torch.get_float32_matmul_precision(), 'warmup': args.warmup,
        'step_ms': times, 'median_step_ms': statistics.median(times), 'peaks': peaks,
        'peak_allocated_bytes': max(p['allocated'] for p in peaks),
        'peak_reserved_bytes': max(p['reserved'] for p in peaks), 'last_loss': loss_value,
        'production_batch_48_frames_50000_verified': False, 'training_started': False}
    path = root / args.output
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    torch.set_float32_matmul_precision(before_precision)
    faulthandler.cancel_dump_traceback_later()
    print(json.dumps({k: v for k, v in report.items() if k != 'source_files'}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
