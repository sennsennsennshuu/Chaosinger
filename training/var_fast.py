"""单卡 BF16 VAR：复用标准 Trainer 的采样、更新、EMA、时钟与提交事务。"""
import json
import os
import time
import uuid

import torch

from basics.config import PROJECT_ROOT
from training.physical_metrics import metric_scalars
from training.runner import Trainer, _training_identity, _capture_rng, _restore_rng
from training.v3_data import collate_v3
from training.var_io import ThreadLoader, make_loader
from training.var_kernels import backend
from training.var_packed import packed_forward
from training.var_validation import ValidationPipeline
from utils.checkpoint import CheckpointError, atomic_json, file_sha256, stable_hash


def collate_variance(items):
    """在完整读验、增强结束后裁去仅供声学/波形模型和物理验证消费的字段。"""
    skipped = {'waveform', 'mel', 'macro_env', 'macro_weight', 'macro_mask', 'state'}
    return collate_v3([{k: v for k, v in row.items() if k not in skipped} for row in items])


def _validation_json(path, payload):
    """使用紧凑 JSON 一次编码，原子替换。完整保留每句的损失支持域和各轴统计。"""
    tmp = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
    try:
        data = json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(',', ':'))
        with tmp.open('x', encoding='utf-8') as handle:
            handle.write(data)
            handle.write('\n')
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def execution_identity():
    """严格绑定内核、验证和加载器。普通断点仅允许经显式 --from-dense 迁移一次。"""
    names = ('training/var_fast.py', 'training/var_validation.py', 'training/var_packed.py',
             'training/var_kernels.py', 'training/var_io.py', 'scripts/train_var.py')
    files = {name: file_sha256(PROJECT_ROOT / name) for name in names}
    return stable_hash({'original': _training_identity(), 'files': files, 'backend': backend()})


def require_fast_device(device, width):
    """真实调用带 dropout 的变长注意力前反向，避免仅凭版本或 GPU 名称判断支持。"""
    if (device.type != 'cuda' or not torch.cuda.is_available()
            or not torch.cuda.is_bf16_supported() or not torch.backends.cuda.is_flash_attention_available()):
        raise RuntimeError('紧凑 VAR 需要 BF16 和变长 Flash Attention；其它设备请使用 scripts.train')
    from training.var_kernels import attention
    with torch.random.fork_rng(devices=[device]), torch.enable_grad():
        qkv = torch.randn(6, 3 * width, device=device, dtype=torch.bfloat16, requires_grad=True)
        cu = torch.tensor([0, 2, 6], device=device, dtype=torch.int32)
        angle = qkv.new_zeros(6, 1, 32)
        out = attention(qkv, angle.cos(), angle.sin(), cu, 4, .1)
        grad, = torch.autograd.grad(out.float().square().mean(), qkv)
        if not torch.isfinite(grad).all() or not grad.abs().sum():
            raise RuntimeError('变长注意力反向检查失败')


def activation_factor(model, device):
    """按真实宽度、紧凑层数和设备容量缩放保留的激活预算，不改组批或梯度累计。"""
    total = torch.cuda.get_device_properties(device).total_memory
    return min(1., total / (31 * 2**30)) * min(
        1., 384 * 18 / (model.hidden_size * (model.phonator_layers + model.flow_layers)))


class FastVarianceTrainer(Trainer):
    pipeline = None

    def __init__(self, config, manifest, *, from_dense=False, **kwargs):
        self.from_dense = from_dense
        t = config.training
        if (config.task != 'variance' or t.compile or t.validation_acoustic_checkpoint
                or t.precision != 'bf16' or int(os.environ.get('WORLD_SIZE', '1')) != 1
                or t.device == 'cpu' or t.validation_device == 'cpu'):
            raise ValueError('紧凑执行要求单卡 BF16 VAR、关闭 compile、同卡独立验证')
        super().__init__(config, manifest, **kwargs)

    def restore(self, path, *, payload=None, switch_dataset=False):
        if self.from_dense:
            if switch_dataset:
                raise CheckpointError('执行路径切换必须使用当前数据集已有的完整断点')
            self.code_identity = _training_identity()
        else:
            self.code_identity = execution_identity()
        # 完整校验配置、源码、数据、优化器槽、EMA、RNG 和采样时钟，不迁移历史特例。
        super().restore(path, payload=payload, switch_dataset=switch_dataset)

    def _configure_training_execution(self):
        t = self.config.training
        if self.distributed or self.device != self.validation_device or self.teacher is not None:
            raise ValueError('紧凑执行只接受单卡独立 VAR')
        if self.from_dense and not 0 < self.step < self.window.stage_updates:
            raise CheckpointError('切换要求已提交且尚未结束的普通预训练断点')
        require_fast_device(self.device, self.config.model.hidden_size)
        self.code_identity = execution_identity()
        self.io_workers = 8 if t.num_workers == 4 and os.name != 'nt' else t.num_workers
        self.prefetch = 3 if os.name != 'nt' else 2
        self._model_forward = self._compact
        # 以 384d/18 层、32 GiB 的在训预算为上限；更宽、更深或显存较小时多做重算。
        # 只改变保留的激活数量，采样帧数、模型层数及梯度都不变。
        self.factor = activation_factor(self.config.model, self.device)
        self.pipeline = ValidationPipeline(self.valid, self.config)
        # 原始运行记录保留在 run.json，另记执行迁移与三个一致的提交时钟。
        record = {'schema_version': 3, 'origin': _training_identity(), 'source_identity': self.code_identity,
            'from_dense': self.from_dense, 'step': self.global_step, 'stage_step': self.step,
            'stage_end': self.window.stage_end, 'microbatch': self.microbatch,
            'ema_updates': self.ema_updates, 'stage': t.dataset_stage, 'validation': len(self.valid),
            'training': len(self.train), 'sampler_epoch': self.sampler.epoch,
            'sampler_cursor': self.sampler.cursor, 'consumed': self.sampler.consumed_batches,
            'io_workers': self.io_workers, 'prefetch': self.prefetch,
            'effective_frames_keep': int(20900 * self.factor), 'backend': backend()}
        atomic_json(self.output / f'packed_{self.global_step:09d}.json', record)
        print('VAR 执行检查', json.dumps(record, ensure_ascii=False), flush=True)

    def _loader(self):
        self.train.set_epoch(self.sampler.epoch)
        if self.train_loader is None:
            t = self.config.training
            self.train_loader = make_loader(self.train, self.sampler, collate_variance,
                self.io_workers, t.seed + self.rank, prefetch=self.prefetch, pin=t.pin_memory)
        return self.train_loader

    def _compact(self, batch):
        heavy = (batch['tokens'].numel() > 6000 * self.factor
                 or batch['frame_mask'].numel() > 50000 * self.factor)
        self.model.encoder.use_checkpoint = heavy
        self.model.prior.sequence.use_checkpoint = heavy
        return packed_forward(self.model, batch, limit=int((16500 if heavy else 20900) * self.factor))

    def validate(self):
        start = time.monotonic()
        rng = _capture_rng(self.device)
        training = self.model.training
        # 空闲显存不足时把原权重暂存 CPU，EMA 验证后恢复到原设备。
        weights = self.model.state_dict()
        free, _ = torch.cuda.mem_get_info(self.device)
        size = sum(v.numel() * v.element_size() for v in weights.values())
        storage = self.device if free > 2 * size + 2**30 else torch.device('cpu')
        raw = {key: value.detach().to(storage, copy=True) for key, value in weights.items()}
        try:
            self.model.load_state_dict(self.ema, strict=True)
            t = self.config.training
            show = self.monitor and self.global_step % t.tensorboard_media_interval == 0
            result = self.pipeline.evaluate(self.model.eval(), self.device, self.global_step,
                                            preview=self._preview if show else None)
            result['step'] = self.global_step
            if self.monitor:
                self.monitor.scalars('valid', result['losses'], self.global_step)
                scalars = {kind + '/' + key: value for kind in ('waveform', 'state')
                           for key, value in metric_scalars(result['physical_metrics'][kind]).items()}
                self.monitor.physical_scalars(scalars, self.global_step)
            _validation_json(self.output / 'validation_latest.json', result)
            print('EMA 验证', self.global_step, result['samples'], result['losses']['total'],
                  '秒', round(time.monotonic()-start, 2), flush=True)
            return result
        finally:
            self.model.load_state_dict(raw, strict=True)
            self.model.train(training)
            _restore_rng(rng, self.device)

    def close(self):
        try:
            if self.pipeline is not None:
                self.pipeline.close()
                self.pipeline = None
        finally:
            try:
                if isinstance(self.train_loader, ThreadLoader):
                    self.train_loader.close()
                    self.train_loader = None
            finally:
                super().close()
