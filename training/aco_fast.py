"""正式 ACO 的单卡执行扩展，仍由原 Trainer 控制更新、采样、发布与验证时钟。"""
import json
import math
import os
import time
from pathlib import Path

import torch

from basics.contract import STATE_DIM
from training import (aco_endpoint, aco_graph, aco_packed, aco_tokens, aco_validation, aco_wave,
                      var_io, var_kernels, var_packed)
from training.runner import Trainer, _training_identity
from training.v3_data import collate_v3
from utils.checkpoint import CheckpointError, atomic_json, file_sha256, stable_hash


def _backend():
    # 已在训的 Linux VAR 后端只导出 Attention 类。本地同时支持原生 CUDA 和可选 Triton。
    if hasattr(var_kernels, 'backend'):
        return var_kernels.backend()
    return {'attention': 'aten_flash_varlen', 'torch': str(torch.__version__),
            'pointwise': 'triton-' + str(var_kernels.triton.__version__)}


def execution_identity():
    """按实际导入文件验签，既绑定冻结主干，又绑定独立安装的执行扩展。"""
    paths = [Path(__file__), *(Path(mod.__file__) for mod in
             (aco_endpoint, aco_graph, aco_packed, aco_tokens, aco_validation, aco_wave,
              var_io, var_kernels, var_packed))]
    return stable_hash({'original': _training_identity(), 'backend': _backend(),
                        'capacity': torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory
                        if torch.cuda.is_available() else 0,
                        'files': {p.name: file_sha256(p) for p in paths}})


def require_fast_device(device, width):
    """用实际宽度执行含 dropout 的变长注意力及反向；探测过程不占用训练随机流。"""
    if (device.type != 'cuda' or not torch.cuda.is_available() or not torch.cuda.is_bf16_supported()
            or not torch.backends.cuda.is_flash_attention_available() or width % 64):
        raise RuntimeError('紧凑 ACO 需要单卡 CUDA、BF16、每头 64 维的变长 Flash Attention')
    with torch.random.fork_rng(devices=[device]), torch.enable_grad():
        qkv = torch.randn(6, 3 * width, device=device, dtype=torch.bfloat16, requires_grad=True)
        cu = torch.tensor([0, 2, 6], device=device, dtype=torch.int32)
        pos = qkv.new_zeros(6, 1, 32)
        fn = var_kernels.attention if hasattr(var_kernels, 'attention') else var_kernels.Attention.apply
        y = fn(qkv, pos.cos(), pos.sin(), cu, 4, .1)
        grad, = torch.autograd.grad(y.float().square().mean(), qkv)
        if not torch.isfinite(grad).all() or not grad.abs().sum():
            raise RuntimeError('变长注意力反向检查失败')


def activation_budget(capacity, width):
    """预算以 384d/21 层等价帧计，按卡容量预留模型、优化器、教师和声码器空间。

    更宽的模型在两条执行路径内还会依据真实通道数和层数折算。小显存只重算，
    不改变训练批次、句长、监督、积分或模型。此预算不保证任意批次均能装入小卡。
    """
    usable = max(0., min(1., (capacity / 2**30 - 11 - 5 * ((width / 384)**2 - 1)) / 20))
    return int(10200 * usable), int(1800 * usable)


def install_execution(owner):
    """只替换当前实例。原 condition 仍决定每句哪些帧、哪些轴由冻结教师提供。"""
    model, teacher = owner.model, owner.teacher
    available = torch.cuda.get_device_properties(owner.device).total_memory
    limits = activation_budget(available, owner.config.model.hidden_size)
    aco_packed.install_packed(model, limit=limits[0])
    aco_endpoint.install_endpoint(model.flow, limit=limits[1])
    limits = aco_tokens.install(model, available, limits)
    # 每个图桶都要保留工作区。小卡只为短句保留小桶，其他句子由
    # 同一个紧凑积分器按预算重算，不能靠减少真实帧数腾出显存。
    width = owner.config.model.hidden_size
    # 固定到训练配置允许的最长短窗。完整八步积分仍在整句上进行，图只处理波形损失。
    # 在 DataLoader 的锁页线程启动前录制，禁止在验证或其他实例中替换全局函数。
    sr, hop = owner.config.audio['sample_rate'], owner.config.audio['hop_size']
    frames = math.floor(owner.config.training.waveform_max_seconds / (hop / sr))
    if available >= 7.5 * 2**30 and 1 <= frames <= 86 and getattr(owner, 'vocoder', None) is not None:
        owner.vocoder._aco_waveform_objectives = aco_wave.WaveformGraph(owner.device, frames, sr, hop)
    if (width == 384 and available >= 30 * 2**30) or (width == 768 and available >= 64 * 2**30):
        model.flow._aco_graphs = aco_graph.VelocityGraphs((768, 1280, 1792, 2304, 3072, 4096))
    elif width == 384 and available >= 7.5 * 2**30:
        sizes = (384, 768) if available < 15 * 2**30 else (512, 1024, 1536, 2048)
        model.flow._aco_graphs = aco_graph.VelocityGraphs(sizes)
    # 正式训练的 condition 在 BF16 域中，原生验证的教师在 FP32 域中。
    # 只在前者使用变长内核，验证时不能把教师精度一起降到 BF16。
    def predict(batch, overrides=None):
        if (overrides is not None or not torch.is_autocast_enabled('cuda')
                or torch.get_autocast_dtype('cuda') != torch.bfloat16):
            return teacher._aco_original_forward(batch, overrides)
        with torch.no_grad():
            return var_packed.packed_forward(teacher, batch)

    if not hasattr(teacher, '_aco_original_forward'):
        teacher._aco_original_forward = teacher.forward
    teacher.forward = predict
    owner._model_forward = model.forward
    return limits


class FastAcousticTrainer(Trainer):
    def __init__(self, config, manifest, *, from_dense=False, **kwargs):
        self.from_dense = from_dense
        t = config.training
        if (config.task != 'acoustic' or t.compile or t.precision != 'bf16'
                or t.validation_acoustic_checkpoint or int(os.environ.get('WORLD_SIZE', '1')) != 1
                or config.loss.waveform_gradient_mode != 'coupled' or config.model.flow_steps != 8
                or config.model.hidden_size != config.model.num_heads * 64):
            raise ValueError('紧凑 ACO 仅支持单卡 BF16、完整八步 coupled 训练与独立 EMA 验证')
        super().__init__(config, manifest, **kwargs)

    def restore(self, path, *, payload=None, switch_dataset=False):
        if self.from_dense and switch_dataset:
            raise CheckpointError('执行路径切换必须使用当前数据集已有的完整断点')
        # 切换时只接受原生完整断点。后续每次恢复均严格匹配扩展身份。
        self.code_identity = _training_identity() if self.from_dense else execution_identity()
        super().restore(path, payload=payload, switch_dataset=switch_dataset)

    def _configure_training_execution(self):
        if (self.distributed or self.teacher is None or self.device.type != 'cuda'
                or self.teacher_device != self.device or self.validation_device != self.device
                or self.teacher.training or any(p.requires_grad for p in self.teacher.parameters())):
            raise ValueError('ACO 需要同卡验证和同卡冻结的 VAR 教师')
        if self.from_dense and not 0 < self.step < self.window.stage_updates:
            raise CheckpointError('切换执行路径需要当前阶段尚未完成的普通断点')
        t = self.config.training
        require_fast_device(self.device, self.config.model.hidden_size)
        self.code_identity = execution_identity()
        limits = install_execution(self)
        # 此时已严格恢复权重和 RNG，尚未创建锁页预取线程。后续批次只重放，
        # 避免 CUDA 在图捕获中碰到另一个线程的一次主机内存分配而失效。
        graphs = getattr(self.model.flow, '_aco_graphs', None)
        if graphs is not None:
            graphs.prepare(self.model.flow.sequence.layers, device=self.device,
                           width=self.config.model.hidden_size, state_dim=STATE_DIM)
            if any(p.grad is not None for p in self.model.parameters()):
                raise RuntimeError('ACO 录图后发现未提交的模型梯度')
        self._io_workers = t.num_workers
        record = {'schema_version': 3, 'origin': _training_identity(), 'source_identity': self.code_identity,
                  'from_dense': self.from_dense, 'step': self.global_step, 'stage_step': self.step,
                  'stage_end': self.window.stage_end, 'stage': t.dataset_stage, 'microbatch': self.microbatch,
                  'ema_updates': self.ema_updates, 'training': len(self.train), 'validation': len(self.valid),
                  'teacher': self.teacher_identity, 'sampler_epoch': self.sampler.epoch,
                  'sampler_cursor': self.sampler.cursor, 'consumed': self.sampler.consumed_batches,
                  'retained_frames': limits, 'backend': _backend(), 'workers': self._io_workers,
                  'encoder_token_budget': getattr(self.model.encoder, '_aco_token_limit', 0),
                  'graph_sizes': getattr(getattr(self.model.flow, '_aco_graphs', None), 'sizes', ())}
        atomic_json(self.output / f'aco_packed_{self.global_step:09d}.json', record)
        print('ACO 执行检查', json.dumps(record, ensure_ascii=False), flush=True)

    def _loader(self):
        self.train.set_epoch(self.sampler.epoch)
        if self.train_loader is None:
            t = self.config.training
            self.train_loader = var_io.make_loader(self.train, self.sampler, collate_v3,
                self._io_workers, t.seed + self.rank, prefetch=t.prefetch_factor, pin=t.pin_memory)
        return self.train_loader

    def validate(self):
        start = time.monotonic()
        result = aco_validation.validate_aco(self)
        print('ACO 全量 EMA 验证', self.global_step, result['samples'], result['losses']['total'],
              '秒', round(time.monotonic() - start, 2), flush=True)
        return result

    def close(self):
        try:
            if isinstance(self.train_loader, var_io.ThreadLoader):
                self.train_loader.close()
                self.train_loader = None
        finally:
            super().close()
