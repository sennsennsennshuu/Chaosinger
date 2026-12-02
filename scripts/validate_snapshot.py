"""CPU/GPU 只读快照验证与晚到结果发布：不训练、不占训练锁、不写正式断点。"""
from __future__ import annotations

import argparse
from contextlib import contextmanager, redirect_stderr, redirect_stdout
import ctypes
import json
import os
from pathlib import Path
import sys
import time
import traceback
from types import SimpleNamespace
import uuid

# 必须在导入项目配置/模型前登记磁盘源码：常驻消费者不能拿旧的已加载类
# 接新目标快照。源码升级后在下一任务前交还锁，由管理器以真实解释器重启。
import hashlib
_RUNTIME_PATHS = ('scripts/validate_snapshot.py', 'basics/config.py',
    'modules/neural/split.py', 'modules/neural/split_objective.py',
    'modules/neural/flow_start_terminal.py', 'modules/neural/singing_texture.py',
    'training/split_validation.py', 'training/runner.py', 'training/tensorboard.py')


def _runtime_sources():
    """只读很小的源码集合；不存在的可选模块也进入版本身份。"""
    return {name: hashlib.sha256(Path(name).read_bytes()).hexdigest()
            if Path(name).is_file() else None for name in _RUNTIME_PATHS}


_LOADED_RUNTIME_SOURCES = _runtime_sources()


from training.async_validation import (_POSITION, _atomic_json, _check_result, _failure,
                                       _jobs, _pending_jobs, _read_json, _relative, _weights_sha256, publish_result)
from utils.checkpoint import contained_path, file_sha256


def _owner_alive(pid: int) -> bool:
    """Windows 不用 os.kill(pid, 0)，避免其不同于 POSIX 的终止语义。"""
    if os.name == 'nt':
        kernel = ctypes.WinDLL('kernel32', use_last_error=True)
        kernel.OpenProcess.restype = ctypes.c_void_p
        kernel.OpenProcess.argtypes = (ctypes.c_ulong, ctypes.c_int, ctypes.c_ulong)
        kernel.GetExitCodeProcess.argtypes = (ctypes.c_void_p, ctypes.POINTER(ctypes.c_ulong))
        kernel.CloseHandle.argtypes = (ctypes.c_void_p,)
        handle = kernel.OpenProcess(0x1000, False, pid)
        if not handle:
            return ctypes.get_last_error() == 5
        try:
            code = ctypes.c_ulong()
            return bool(kernel.GetExitCodeProcess(handle, ctypes.byref(code))) and code.value == 259
        finally:
            kernel.CloseHandle(handle)
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


@contextmanager
def _consumer_lock(queue: Path, *, lock_name='.consumer.lock'):
    """独立消费者专用 OS 锁；不读取/占用任何训练锁。崩溃后系统自动释放。"""
    with (queue / lock_name).open('a+b') as handle:
        handle.seek(0, 2)
        if handle.tell() == 0:
            handle.write(b'0')
            handle.flush()
        handle.seek(0)
        try:
            if os.name == 'nt':
                import msvcrt
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            yield False
            return
        try:
            yield True
        finally:
            handle.seek(0)
            if os.name == 'nt':
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


@contextmanager
def evaluation_device_lock(queue: Path, device: str, *, priority: str = 'validation'):
    """GPU 全库验证与媒体共用互斥锁，防止两份额外模型同时挤占训练显存。

    CPU 保持旧行为；锁只管独立评估，不暂停训练，也不占训练锁。
    """
    if priority not in ('validation', 'media'):
        raise ValueError('评估任务类型无效')
    if not str(device).startswith('cuda'):
        yield
        return
    queue.mkdir(parents=True, exist_ok=True)
    while True:
        with _consumer_lock(queue, lock_name='.gpu_evaluation.lock') as acquired:
            if acquired:
                yield
                return
        time.sleep(.1)


def _evaluation_device(device: str):
    """独立 GPU 只读评估固定 FP32，并把缓存分配上限限制在 4 GiB。"""
    import torch
    target = torch.device(device)
    if target.type not in ('cpu', 'cuda'):
        raise ValueError('只读评估只支持 CPU 或 CUDA')
    if target.type == 'cuda':
        if not torch.cuda.is_available():
            raise RuntimeError('已要求 GPU 评估，但 CUDA 不可用；不能伪报 GPU 执行')
        target = torch.device('cuda', target.index or 0)
        total = torch.cuda.get_device_properties(target).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1., 4096 * 1024**2 / total), target)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.set_float32_matmul_precision('highest')
    return target


def evaluation_environment(device: str) -> None:
    """兼容常驻旧管理器隐藏 CUDA 的历史子进程环境，显式 GPU 策略才恢复0号卡。"""
    if device == 'cpu':
        os.environ['CUDA_VISIBLE_DEVICES'] = ''
    elif os.environ.get('CUDA_VISIBLE_DEVICES') == '':
        os.environ['CUDA_VISIBLE_DEVICES'] = '0'


def queue_evaluation_device(queue: Path, requested: str) -> str:
    """队列资源策略可在不重启训练的情况下切换新消费者的执行设备。

    独立侧文件优先于历史管理器固定传入的 CPU 参数；它不修改模型配置、
    批大小、样本、种子或精度。没有侧文件时原 CPU 命令行为逐项保持。
    """
    path = queue / 'device_policy.json'
    if not path.exists():
        return requested
    policy = _read_json(path)
    if (set(policy) != {'schema_version', 'device'} or policy['schema_version'] != 1
            or policy['device'] not in ('cpu', 'cuda', 'cuda:0')):
        raise ValueError('验证设备策略无效')
    return policy['device']


class _MediaCollector:
    """实现原 monitor 的验证接口，只落媒体数组；从不创建 SummaryWriter。"""

    def __init__(self, snapshot: dict, directory: Path):
        self.snapshot, self.directory = snapshot, directory
        self.image_previews_enabled = snapshot.get('preview_images', False)
        self.items: list[dict] = []

    def media_due(self, step):
        settings = self.snapshot['config']['training']
        return bool(settings.get('tensorboard', True) and
                    self.snapshot.get('media_due', step > 0 and
                                      step % settings['tensorboard_media_interval'] == 0))

    def _save(self, kind, tag, step, arrays):
        import numpy as np
        import torch
        if step != self.snapshot['progress']['step']:
            raise ValueError('媒体步号与快照不一致')
        values = {}
        for key, value in arrays.items():
            if isinstance(value, torch.Tensor):
                value = value.detach().cpu().float().numpy()
            values[key] = np.asarray(value)
            if values[key].dtype.kind not in 'biuf' or not np.isfinite(values[key]).all():
                raise ValueError(f'媒体数组 {key} 必须为有限数值')
        self.directory.mkdir(exist_ok=True)
        path = self.directory / f'{len(self.items):04d}_{uuid.uuid4().hex}.npz'
        temporary = path.with_suffix('.tmp')
        try:
            with temporary.open('xb') as handle:
                np.savez(handle, **values)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)
        self.items.append({'kind': kind, 'tag': tag, 'step': step, 'path': _relative(path),
                           'sha256': file_sha256(path)})

    def log_image(self, tag, image, step):
        self._save('image', tag, step, {'image': image})

    def log_spectrogram_pair(self, tag, reference, generated, step):
        from training.tensorboard import _mel_pair
        _mel_pair(reference, generated)
        self._save('spectrogram_pair', tag, step, {'reference_mel': reference, 'generated_mel': generated})

    def log_preview(self, tag, step, **arrays):
        from training.tensorboard import _mel_pair, _audio_pair
        _mel_pair(arrays['reference_mel'], arrays['generated_mel'])
        _audio_pair(arrays['reference_audio'], arrays['generated_audio'], arrays['sample_rate'], .98)
        self._save('preview', tag, step, arrays)

    def log_acoustic_preview(self, tag, step, **arrays):
        """完整保存三联媒体，交回主 writer 时再施加一份共用试听增益。"""
        self._save('acoustic_preview', tag, step, arrays)

    def log_validation(self, *args, **kwargs):
        """完整指标由 _validate_primary 返回，主进程负责按原接口发布。"""

    def flush(self):
        """每份媒体在发布路径前已经 fsync，无事件缓冲区需要刷新。"""


def evaluate_snapshot(snapshot: dict, job: dict, *, cpu_threads: int = 4, device: str = 'cpu',
                      variance_preview_monitor=None, acoustic_preview_monitor=None) -> tuple[dict, list]:
    """轻量只读 Runner：复用原验证算法，但不调用训练初始化/优化器/资源调节。"""
    import torch
    from basics.config import config_from_dict
    from training.runner import (TrainingRunner, PreparedInventory, ModelEMA, _new_model,
                                 _seed_everything, _validate_weights)
    from torch.utils.data import DataLoader

    class ReadonlyRunner(TrainingRunner):
        def _loader(self, split, sampler):
            if split != 'valid':
                raise RuntimeError('只读验证不能打开训练 DataLoader')
            from training.data import collate_batch
            from training.split_data import collate_split_batch
            generator = torch.Generator(device='cpu').manual_seed(
                (self.config.training.seed + sampler.epoch + 104729) % 2**63)
            return DataLoader(self.datasets['valid'], batch_sampler=sampler, num_workers=0,
                              collate_fn=collate_batch if self.config.task == 'unified' else collate_split_batch,
                              generator=generator, pin_memory=False)

        def save(self):
            raise RuntimeError('只读验证禁止写 checkpoint')

        def run(self, *args, **kwargs):
            raise RuntimeError('只读验证禁止启动训练')

    torch.set_num_threads(cpu_threads)
    target = _evaluation_device(device)
    config = config_from_dict(snapshot['config'])
    # 两种执行设备都使用原 FP32 验证；源快照配置不变。
    config.training.device, config.training.devices, config.training.precision = str(target), 1, 'fp32'
    # 快照只读 Runner 不运行训练/保存；媒体仍显式写当前 job_dir。
    # 使用该 run 固定的只读工作目录，避免把临时 job 名带入缓存契约键，
    # 每个快照都重新扫描几十 GB 的同一份已校验容器。缓存仍检查所有文件身份。
    config.training.output_dir = _relative(
        contained_path(config.training.output_dir) / 'async_validation' / 'readonly_eval')
    _seed_everything(config.training.seed)
    directory = contained_path(job['job_dir'])
    prepared_dir = contained_path(config.training.prepared_dir)
    manifest = prepared_dir / 'valid.jsonl'
    metadata = snapshot['metadata']
    expected = metadata.get('data', {}).get('splits', {}).get('valid', {}).get('manifest_sha256')
    if expected is not None and file_sha256(manifest) != expected:
        raise ValueError('验证 manifest 已变化，与快照 metadata 不符')
    if config.task == 'unified':
        from training.data import PreparedDataset
        dataset = PreparedDataset(_relative(manifest))
    else:
        from training.split_data import SplitDataset
        dataset = SplitDataset(_relative(manifest), config)
    runner = None
    try:
        if dataset.tables != snapshot['tables']:
            raise ValueError('验证集固定映射与快照 tables 不符')
        records = getattr(dataset, 'records', None)
        if records is None:
            records = dataset.items
        lengths = getattr(dataset, 'frame_lengths', None)
        if lengths is None:
            lengths = dataset.lengths
        if not records or len(records) != len(lengths):
            raise ValueError('验证集为空或帧数清单不完整')
        supplied = snapshot.get('prepared')
        if supplied is not None:
            if (supplied['tables'] != snapshot['tables'] or supplied['metadata'] != metadata
                    or supplied['records']['valid'] != records
                    or list(supplied['lengths']['valid']) != list(lengths)):
                raise ValueError('prepared 与快照/验证 manifest 不符')
        prepared = PreparedInventory(snapshot['tables'], {'valid': records}, {'valid': list(lengths)}, metadata)
        # 提供惰性单进程描述，避免构造 DistributedContext 或初始化通信组。
        runner = ReadonlyRunner(config, prepared, SimpleNamespace(active=False, primary=True))
        runner.device = target
        runner.datasets['valid'] = dataset
        runner.progress.update(snapshot['progress'])
        runner.exposure = dict(snapshot['exposure'])
        runner.model = _new_model(config, prepared.tables).cpu()
        _validate_weights(snapshot['model'], runner.model.state_dict(), '异步模型')
        runner.model.load_state_dict(snapshot['model'], strict=True)
        runner.model.requires_grad_(False).eval()
        runner.model.to(target)
        if config.task == 'unified':
            from modules.neural.objective import NativeObjective
            runner.objective = NativeObjective(config).to(target).eval()
        else:
            from modules.neural.split_objective import SplitObjective
            runner.objective = SplitObjective(config).to(target).eval()
        if any(parameter.requires_grad for parameter in runner.objective.parameters()):
            raise ValueError('验证目标包含未冻结的参数')
        runner.ema = ModelEMA(runner.model, config.training.ema_decay)
        state = snapshot.get('ema_state', {'enabled': snapshot['ema'] is not None,
                    'decay': config.training.ema_decay,
                    'updates': snapshot['progress']['step'] if snapshot['ema'] is not None else 0})
        runner.ema.load(snapshot['ema'], state, runner.model)
        if runner.ema.updates != (snapshot['progress']['step'] if snapshot['ema'] is not None else 0):
            raise ValueError('EMA 更新次数与快照步数不符')
        if config.task == 'acoustic':
            runner._initialize_acoustic_teacher()
            if config.loss.waveform > 0 and acoustic_preview_monitor is None:
                from modules.vocoders.pc_nsf import PCNSFHiFiGAN
                from utils.audio import AudioSpec
                runner.training_vocoder = PCNSFHiFiGAN(contained_path(config.vocoder_checkpoint),
                                                       AudioSpec.from_config(config.audio), device=str(target))
        if variance_preview_monitor is not None:
            # 旧运行只补固定样本的图片，复用同一 EMA、数据与绘图入口。
            from training.split_validation import collect_variance_previews
            runner.tensorboard = variance_preview_monitor
            return collect_variance_previews(runner), []
        if acoustic_preview_monitor is not None:
            # 仅补已有快照的固定媒体，不重做全库 loss 或声码器波形目标。
            from training.acoustic_previews import collect_acoustic_previews
            runner.tensorboard = acoustic_preview_monitor
            return collect_acoustic_previews(runner), []
        collector = _MediaCollector(snapshot, directory / 'media')
        runner.tensorboard = collector
        result = runner._validate_primary()
        if any(result.get(key) != snapshot['progress'][key] for key in _POSITION):
            raise ValueError('原验证入口返回错步结果')
        if hasattr(runner, 'optimizer') or any(parameter.grad is not None for parameter in runner.model.parameters()):
            raise RuntimeError('只读验证意外创建优化器或梯度')
        result['async_execution'] = {'device': str(target), 'precision': 'fp32', 'cpu_threads': cpu_threads,
                                     'gpu_memory_limit_mib': 4096 if target.type == 'cuda' else None,
                                     'optimizer_created': False, 'optimizer_steps': 0,
                                     'checkpoint_written': False}
        return result, collector.items
    finally:
        # 即便验证或关闭失败，外层也只发布 failed 回执。模型/声码器无后台进程。
        try:
            if runner is not None:
                for iterator in list(runner.iterators):
                    runner._close_iterator(iterator)
                for name in ('variance_teacher', 'training_vocoder', 'preview_vocoder'):
                    resource = getattr(runner, name, None)
                    close = getattr(resource, 'close', None)
                    if callable(close):
                        close()
        finally:
            dataset.close()
            if target.type == 'cuda':
                runner = None
                import gc
                gc.collect()
                torch.cuda.empty_cache()


def process_job(job: dict, *, cpu_threads: int = 4, evaluator=None, session_id=None, device: str = 'cpu') -> dict:
    """一次任务所有异常留在其 worker.log，并转化成带完整身份的失败回执。"""
    import torch
    directory = contained_path(job['job_dir'])
    _atomic_json(directory / 'running.json', {'pid': os.getpid(), 'session_id': session_id,
                                             'started_ns': time.time_ns()})
    with contained_path(job['log_path']).open('a', encoding='utf-8', buffering=1) as log:
        with redirect_stdout(log), redirect_stderr(log):
            try:
                path = directory / 'snapshot.pt'
                if file_sha256(path) != job['snapshot_sha256']:
                    raise ValueError('snapshot.pt SHA256 与提交回执不一致')
                snapshot = torch.load(path, map_location='cpu', weights_only=True)
                if snapshot.get('snapshot_id') != job['snapshot_id'] or any(
                        snapshot['progress'][key] != job[key] for key in _POSITION):
                    raise ValueError('快照身份/进度与提交回执不一致')
                if str(device).startswith('cuda'):
                    with evaluation_device_lock(directory.parent.parent, device):
                        validation, media = (evaluator or evaluate_snapshot)(snapshot, job, cpu_threads=cpu_threads, device=device)
                else:
                    validation, media = (evaluator or evaluate_snapshot)(snapshot, job, cpu_threads=cpu_threads)
                result = {**job, 'status': 'passed', 'validation': validation, 'media': media,
                          'weights_sha256': _weights_sha256(snapshot['model'], snapshot['ema']),
                          'error': None, 'finished_ns': time.time_ns()}
                _check_result(result, job)
            except BaseException as error:
                traceback.print_exc()
                result = _failure(job, str(error), error_type=type(error).__name__)
            _atomic_json(directory / 'result.json', result)
            print(json.dumps({'snapshot_id': job['snapshot_id'], 'status': result['status']}, ensure_ascii=False), flush=True)
    return result


def publish_results(output_dir: str) -> list[dict]:
    """主 writer 已关闭后发布未确认结果，所有事件仍位于原 run，不创建分支 run。"""
    queue = contained_path(output_dir) / 'async_validation'
    with _consumer_lock(queue, lock_name='.publisher.lock') as acquired:
        if not acquired:
            raise RuntimeError('另一个验证结果发布器正在发布，请稍后重试')
        return _publish_results(output_dir)


def _publish_results(output_dir: str) -> list[dict]:
    """调用者已持发布锁，损坏单任务只生成失败回执，不阻止后续有效任务。"""
    import torch
    from training.tensorboard import TensorBoardMonitor
    queue = contained_path(output_dir) / 'async_validation'
    published = []
    for job in _jobs(queue):
        directory = contained_path(job['job_dir'])
        if (directory / 'published.json').exists() or not (directory / 'result.json').exists():
            continue
        try:
            result = _read_json(directory / 'result.json')
            _check_result(result, job)
        except Exception as error:
            original = directory / 'invalid_result.json'
            if not original.exists():
                original.write_bytes((directory / 'result.json').read_bytes())
            result = _failure(job, str(error), error_type='ResultBindingError')
            _atomic_json(directory / 'result.json', result)
        if result['status'] != 'passed':
            published.append({'snapshot_id': job['snapshot_id'], 'status': 'failed', 'error': result['error']})
            continue
        if file_sha256(directory / 'snapshot.pt') != job['snapshot_sha256']:
            raise ValueError('发布时快照 hash 已变化')
        snapshot = torch.load(directory / 'snapshot.pt', map_location='cpu', weights_only=True)
        config = snapshot['config']
        if not config['training'].get('tensorboard', True):
            _atomic_json(directory / 'published.json', {'status': 'disabled', 'snapshot_id': job['snapshot_id']})
            continue
        if contained_path(config['training']['output_dir']) != contained_path(output_dir):
            raise ValueError('TensorBoard 发布目标与快照训练输出目录不一致')
        log_dir = contained_path(output_dir) / 'tensorboard'
        monitor = TensorBoardMonitor(log_dir, task=config['task'])
        try:
            receipt = publish_result(result, monitor)
        finally:
            monitor.close()
        published.append(receipt)
    return published


def _runtime_current(queue: Path, session_id: str) -> bool:
    """来源变化只退出消费者，不把尚未计算的快照写成质量失败。"""
    actual = _runtime_sources()
    if actual == _LOADED_RUNTIME_SOURCES:
        return True
    _atomic_json(queue / f'runtime_changed_{session_id}.json', {
        'status': 'consumer_exit_before_next_job_runtime_changed', 'pid': os.getpid(),
        'loaded_sources': _LOADED_RUNTIME_SOURCES, 'current_sources': actual,
        'result_written': False, 'quality_accepted': False})
    return False


def _selected_jobs(queue: Path, waiting: list[dict]) -> list[dict]:
    """按明确的收敛节点计划选取任务，避免最新优先越过必须验收的节点。

    仅改变尚未开始的任务顺序；不覆盖快照、原失败或已发布结果。
    未提供计划时完全保留原 FIFO/最新优先行为。保留其余任务时不删除
    或伪造其终态，计划内尚未入队的节点由原消费者等待协议处理。
    """
    path = queue / 'selection_policy.json'
    if not path.exists():
        return waiting
    policy = _read_json(path)
    steps = policy.get('steps')
    if (set(policy) != {'schema_version', 'steps', 'hold_other_steps'}
            or policy['schema_version'] != 1 or type(steps) is not list or not steps
            or any(type(step) is not int or step <= 0 for step in steps)
            or len(set(steps)) != len(steps) or type(policy['hold_other_steps']) is not bool):
        raise ValueError('验证节点计划无效；不得改变任务身份或质量门槛')
    ranks = {step: rank for rank, step in enumerate(steps)}
    selected = sorted((job for job in waiting if job['step'] in ranks),
                      key=lambda job: ranks[job['step']])
    return selected if policy['hold_other_steps'] else selected + [
        job for job in waiting if job['step'] not in ranks]


def serve_queue(queue: Path, *, owner_pid: int, session_id: str, cpu_threads: int,
                evaluator=None, latest_first: bool = False, device: str = 'cpu') -> int:
    """串行消化完整验证；默认 FIFO，显式选择最新时每完成一个任务重新选取。

    不抢占运行中的验证，不清空历史任务，也不改变中断任务的失败/发布协议。
    持有同一个消费者 OS 锁期间只运行一个任务，不增加第二个验证 worker。
    """
    close_path = queue / f'close_{session_id}.json'
    release_path = queue / f'writer_released_{session_id}.json'
    with _consumer_lock(queue) as acquired:
        if not acquired:
            return 0
        _atomic_json(queue / f'ready_{session_id}.json', {'pid': os.getpid()})
        while True:
            if not _runtime_current(queue, session_id):
                return 0
            waiting = _selected_jobs(queue, _pending_jobs(queue, latest_first=latest_first))
            # 最新优先不能固定整批候选：长任务完成期间可能已有更新快照入队。
            # 每次只取一项并重新扫描，默认 FIFO 则保留原先的整批遍历行为。
            if latest_first:
                waiting = waiting[:1]
            for job in waiting:
                if not _runtime_current(queue, session_id):
                    return 0
                directory = contained_path(job['job_dir'])
                if (directory / 'superseded.json').exists():
                    continue
                if (directory / 'running.json').exists():
                    _atomic_json(directory / 'result.json', _failure(job, '前一个消费者中断，任务验证未完成'))
                else:
                    if str(device).startswith('cuda'):
                        process_job(job, cpu_threads=cpu_threads, evaluator=evaluator, session_id=session_id, device=device)
                    else:
                        process_job(job, cpu_threads=cpu_threads, evaluator=evaluator, session_id=session_id)
            if waiting:
                continue
            owner_alive = _owner_alive(owner_pid)
            closing = _read_json(close_path) if close_path.exists() else None
            writer_state_path = queue / 'writer.json'
            writer = _read_json(writer_state_path) if writer_state_path.exists() else None
            # 新训练世代可能已取得同目录；旧 session 的释放标记不能授权写新 writer。
            writer_available = (bool(writer['released']) or not _owner_alive(writer['owner_pid'])) if writer else (
                release_path.exists() or not owner_alive)
            if writer_available:
                try:
                    publish_results(_relative(queue.parent))
                except BaseException as error:
                    traceback.print_exc()
                    _atomic_json(queue / f'publication_error_{session_id}.json',
                                 {'type': type(error).__name__, 'message': str(error)})
                    return 1
                if closing is not None or not owner_alive:
                    return 0
            if closing is not None:
                # 显式等待只用于测试/离线调用；结果仍可由主进程 poll 或发布命令收割。
                if closing.get('wait'):
                    return 0
                # 主进程仍存活时等待 writer 释放，避免并发写事件与恢复 purge 交错。
                if all(not torch_config_enabled(job) for job in _jobs(queue)):
                    return 0
            time.sleep(.1)


def torch_config_enabled(job: dict) -> bool:
    """只用于退出判断；加载明确 weights_only 快照，失败时保守保留发布通道。"""
    import torch
    try:
        snapshot = torch.load(contained_path(job['job_dir']) / 'snapshot.pt', map_location='cpu', weights_only=True)
        return bool(snapshot['config']['training'].get('tensorboard', True))
    except Exception:
        return True


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--queue')
    mode.add_argument('--publish-results', action='store_true')
    parser.add_argument('--output-dir')
    parser.add_argument('--device', choices=('cpu', 'cuda', 'cuda:0'), default='cpu',
                        help='只读评估设备；队列device_policy.json优先，精度仍为FP32')
    parser.add_argument('--cpu-threads', type=int, default=4)
    parser.add_argument('--owner-pid', type=int)
    parser.add_argument('--session-id')
    parser.add_argument('--latest-first', action='store_true',
                        help='队列模式：每完成一个完整验证后优先最新有效快照；历史任务保留待补算')
    args = parser.parse_args(argv)
    if args.cpu_threads < 1:
        parser.error('--cpu-threads 必须是正整数')
    if args.publish_results:
        if args.latest_first:
            parser.error('--latest-first 只用于 --queue 消费模式，不改变结果发布顺序')
        if not args.output_dir:
            parser.error('--publish-results 需要 --output-dir；必须在原 writer 关闭后运行')
        print(json.dumps(publish_results(args.output_dir), ensure_ascii=False))
        return 0
    if args.owner_pid is None or not args.session_id or not all(c in '0123456789abcdef' for c in args.session_id):
        parser.error('队列消费者需要 --owner-pid 和十六进制 --session-id')
    device = queue_evaluation_device(contained_path(args.queue), args.device)
    # 仅 CPU 隐藏 CUDA；GPU 路线不初始化通信组、不创建训练优化器。
    evaluation_environment(device)
    import torch
    torch.set_num_threads(args.cpu_threads)
    torch.set_num_interop_threads(1)
    options = dict(owner_pid=args.owner_pid, session_id=args.session_id,
                   cpu_threads=args.cpu_threads, latest_first=args.latest_first)
    if device != 'cpu':
        options['device'] = device
    return serve_queue(contained_path(args.queue), **options)


if __name__ == '__main__':
    raise SystemExit(main())
