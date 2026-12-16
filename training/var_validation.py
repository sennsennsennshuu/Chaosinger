"""VAR 无 ACO 时缓存真实录音的物理指标；每轮重算每句损失、状态及配对统计。"""
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
import math
import multiprocessing
import os
from pathlib import Path
import shutil
import time

import torch

from basics.config import PROJECT_ROOT, project_path
from training.physical_metrics import (aggregate_physical_metrics, aggregate_state_physical_metrics,
                                       state_physical_metrics)
from training.physical_objective import supervised_objectives
from training.physical_validation import validation_physical_metrics
from training.v3_data import collate_v3
from training.var_io import make_loader, close_loader
from utils.checkpoint import atomic_json, stable_hash, file_sha256


def reference_path(dataset, config):
    """包括实际数据清单和验证子集，防止 UID 相同、录音不同的缓存串用。"""
    files = ('training/physical_metrics.py', 'training/physical_validation.py',
             'training/v3_data.py', 'training/context.py', 'basics/contract.py',
             'training/var_validation.py')
    identity = stable_hash({'reader': dataset.reader.identity, 'valid': dataset.identity,
        'audio': config.audio, 'files': {f: file_sha256(PROJECT_ROOT / f) for f in files},
        'torch': str(torch.__version__)})
    folder = project_path('work/variance_validation', output=True)
    if folder != PROJECT_ROOT / 'work' / 'variance_validation':
        raise ValueError('验证参考目录不能通过链接重定向')
    return folder / (identity + '.json')


def _reference(items, config):
    # 只有 GT 波形与模型输出无关。完整波形仍保留给每轮状态指标计算真实 RMS 分层。
    batch = collate_v3(items)
    wave = validation_physical_metrics(None, {}, batch, config, None)['waveform']
    return items[0]['uid'], wave


def prepare_references(dataset, config, workers):
    """直接复用已冻结的同一个验证集，缺失才生成；摘要损坏时中止，禁止自动覆盖。"""
    target = reference_path(dataset, config)
    if target.is_symlink():
        raise ValueError('拒绝链接验证缓存')
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        groups = [(i,) for i in range(len(dataset))]
        loader = make_loader(dataset, groups, partial(_reference, config=config),
                             workers, config.training.seed)
        waves = {}
        tic = time.monotonic()
        try:
            for i, (uid, wave) in enumerate(loader):
                if uid != dataset.entries[i]['uid'] or uid in waves:
                    raise RuntimeError('真实录音验证顺序错位或 UID 重复')
                waves[uid] = wave
                if len(waves) % 500 == 0:
                    print('测量 GT', len(waves), len(dataset), round(time.monotonic()-tic, 2), flush=True)
        finally:
            close_loader(loader)
        dataset.reader._unchanged()
        if len(waves) != len(dataset):
            raise RuntimeError('真实波形验证未覆盖全部样本')
        atomic_json(target, {'identity': target.stem, 'hash': stable_hash(waves), 'waves': waves})
        del waves
    return load_references(dataset, config)


def load_references(dataset, config):
    target = reference_path(dataset, config)
    if target.is_symlink() or not target.is_file():
        raise ValueError('验证参考必须是普通文件')
    payload = json.loads(target.read_bytes())
    waves = payload['waves']
    if (payload['identity'] != target.stem or payload['hash'] != stable_hash(waves)
            or len(waves) != len(dataset) or set(waves) != {e['uid'] for e in dataset.entries}):
        raise ValueError('验证录音集合或摘要不匹配，禁止使用')
    return waves


def _cache_limit(groups):
    """Windows 用可用物理内存估算；Linux 另约束共享内存和文件描述符，资源不足按轮读盘。"""
    try:
        import psutil
        limit = min(13 * 2**30, psutil.virtual_memory().available // 4)
    except ImportError:
        limit = 0
    if os.name == 'nt':
        return limit
    try:
        import resource
        soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
        needed = 64 * groups + 2048
        if soft != resource.RLIM_INFINITY and soft < needed:
            if hard != resource.RLIM_INFINITY and hard < needed:
                return 0
            resource.setrlimit(resource.RLIMIT_NOFILE, (needed, hard))
        return min(limit, max(0, shutil.disk_usage('/dev/shm').free - 14 * 2**30))
    except (ImportError, OSError, ValueError):
        return 0


def _chunks(lengths, frames, count):
    """只对验证排序；返回结果按原索引还原，不影响训练组批或随机数。"""
    batch = []
    for idx in sorted(range(len(lengths)), key=lengths.__getitem__):
        if batch and ((len(batch) + 1) * lengths[idx] > frames or len(batch) >= count):
            yield batch
            batch = []
        batch.append(idx)
    if batch:
        yield batch


def _collate(items):
    # 对 token、音频、谱面保留各自的原始长度（包括不足一个 hop 的尾数）。
    items = [{k: v for k, v in row.items()
              if k not in ('mel', 'macro_env', 'macro_weight', 'macro_mask', 'state')} for row in items]
    lengths = {k: [len(row[k]) for row in items] for k, value in items[0].items()
               if isinstance(value, torch.Tensor) and value.ndim}
    return collate_v3(items), lengths


def _cpu_init():
    torch.set_num_threads(1)


def _sample(batch, sizes, predicted, i):
    """还原该句三个独立的轴，DUR 用音素轴，状态用帧轴，录音保留尾部余数。"""
    one = {k: v[i:i+1, :sizes[k][i]] if k in sizes else v[i:i+1] for k, v in batch.items()}
    pred = {k: v[i:i+1, :sizes['tokens' if k in ('log_duration', 'durations') else 'frame_mask'][i]]
        for k, v in predicted.items()}
    return one, pred


@torch.no_grad()
def _score(batch, sizes, predicted, cfg, step):
    rows = []
    for i, uid in enumerate(batch['uid']):
        one, pred = _sample(batch, sizes, predicted, i)
        loss = {k: float(v) for k, v in supervised_objectives(pred, one, cfg, step).items()}
        if not all(math.isfinite(v) for v in loss.values()):
            raise FloatingPointError('验证目标非有限：' + uid)
        # 与验证原函数共用完整的 RMS 分层、可观测轴和逐句配对逻辑。
        state = state_physical_metrics(pred, {**one, 'hop_size': cfg.audio['hop_size']})
        rows.append((uid, loss, state))
    return rows


def _ordered(results, ids, rows, dataset):
    if len(rows) != len(ids):
        raise ValueError('验证缺失样本')
    for idx, (uid, loss, state) in zip(ids, rows):
        if results[idx] is not None or uid != dataset.entries[idx]['uid']:
            raise ValueError('验证样本错位或重复')
        results[idx] = (uid, loss, state)


class ValidationPipeline:
    """GPU 批量推理，CPU 按原长度逐句计算损失。仅完整、成功的一轮可复用输入。"""
    def __init__(self, dataset, config):
        self.dataset, self.config = dataset, config
        t = config.training
        self.references = prepare_references(dataset, config, min(7, t.num_workers * 2))
        self.groups = list(_chunks(dataset.lengths, min(t.max_batch_frames, 30000),
                                   min(t.max_batch_size, 32)))
        self.cached = []
        self.ceiling = 0 if t.cache_verify_mode == 'every_read' else _cache_limit(len(self.groups))
        self.loader = make_loader(dataset, self.groups, _collate, min(4, t.num_workers), t.seed)
        # spawn 只接收已裁剪的批次与配置；完整 reader、DUR 谱表、CUDA 模型均不跨进程传输。
        workers = min(2 if os.name == 'nt' else 6, t.num_workers * 2, len(self.groups))
        self.pending_limit = min(10, max(1, workers * 2))
        self.pool = (ProcessPoolExecutor(max_workers=workers, initializer=_cpu_init,
                     mp_context=multiprocessing.get_context('spawn')) if workers else None)

    def close(self):
        try:
            if self.pool is not None:
                self.pool.shutdown(wait=True, cancel_futures=True)
        finally:
            self.cached.clear()
            close_loader(self.loader)

    @torch.no_grad()
    def evaluate(self, model, device, step, *, preview=None):
        records = [None] * len(self.dataset)
        todo = deque()
        self.dataset.reader._unchanged()
        reuse = len(self.cached) == len(self.groups)
        stream = self.cached if reuse else self.loader
        cached, size = [], 0
        for ids, (batch, sizes) in zip(self.groups, stream, strict=True):
            if not reuse and self.ceiling:
                size += sum(t.numel() * t.element_size() for t in batch.values() if torch.is_tensor(t))
                if size <= self.ceiling:
                    cached.append((batch, sizes))
                else:
                    cached.clear()
                    self.ceiling = 0
            keys = ('tokens', 'speaker_id', 'language_id', 'frame_mask', 'note_midi', 'note_rest',
                    'note_phase', 'phone_phase', 'note_duration', 'mel2ph', 'duration_score',
                    'speaker_strength')
            inputs = {k: batch[k].to(device, non_blocking=True) for k in keys if k in batch}
            with torch.autocast(device.type, dtype=torch.bfloat16,
                                enabled=self.config.training.precision == 'bf16'):
                output = model(inputs)
            prediction = {k: output[k].cpu() for k in ('state', 'f0_continuous', 'voiced_logits',
                           'oral_polarity_logits', 'log_duration')}
            if preview is not None:
                # 图号取原始索引，按长度排序不改变 TensorBoard 展示的是哪几句。
                for i, idx in enumerate(ids):
                    if idx < self.config.training.num_valid_plots:
                        one, pred = _sample(batch, sizes, prediction, i)
                        for key, axis in (('durations', 'tokens'), ('f0', 'frame_mask')):
                            pred[key] = output[key][i:i+1, :sizes[axis][i]].cpu()
                        preview(model, None, pred, one, idx)
            del output
            args = (batch, sizes, prediction, self.config, step)
            if self.pool is None:
                _ordered(records, ids, _score(*args), self.dataset)
            else:
                todo.append((ids, self.pool.submit(_score, *args)))
                if len(todo) >= self.pending_limit:
                    order, job = todo.popleft()
                    _ordered(records, order, job.result(), self.dataset)
        for order, job in todo:
            _ordered(records, order, job.result(), self.dataset)
        self.dataset.reader._unchanged()
        result = self.combine(records, step, device)
        if not reuse:
            self.cached = cached
        return result

    def combine(self, records, step, device):
        sums, physics = {}, []
        for uid, values, state in records:
            for name, v in values.items():
                sums[name] = sums.get(name, 0.) + v
            physics.append({'state': state, 'waveform': self.references[uid],
                            'waveform_loss_support': None})
        physical = {
            'waveform': aggregate_physical_metrics([v['waveform'] for v in physics]),
            'state': aggregate_state_physical_metrics([v['state'] for v in physics]),
            'prediction_waveform_available': False, 'validation_acoustic': None,
            'scope': 'whole_target_phrase_gt_rms_quartiles; masked_context_and_audio_gaps_excluded'}
        return {'schema_version': 3, 'step': step, 'samples': len(records),
                'losses': {k: v/len(records) for k, v in sums.items()},
                'physical_metrics': physical, 'physical_samples': physics,
                'weights': 'ema', 'device': str(device)}
