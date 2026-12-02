"""训练外的持久化验证队列；只有主进程负责把结果写回原 TensorBoard run。

submit 的同步成本仅为独立 CPU 快照的复制、序列化和原子提交，不等待验证。
任务长期保存在 async_validation/jobs/step_<step>_<uuid>，没有覆盖策略。
close(wait=False) 通知独立消费者排空队列后退出，训练进程可以立即继续。
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import uuid
from typing import Any

import torch

from basics.config import PROJECT_ROOT
from utils.checkpoint import contained_path, cpu_tree, file_sha256


_POSITION = ('step', 'microstep', 'seen_microbatches')
_IDENTITY = ('snapshot_id', *_POSITION, 'snapshot_sha256')


def _relative(path: Path) -> str:
    """跨进程命令及对外回执统一使用真实项目内相对路径。"""
    return path.resolve().relative_to(PROJECT_ROOT).as_posix()


def _atomic_json(path: Path, value: Any) -> None:
    """同目录独占临时文件，完整落盘后替换；读者永远看不到半份 JSON。"""
    temporary = path.with_name(f'.{path.name}.{uuid.uuid4().hex}.tmp')
    try:
        with temporary.open('x', encoding='utf-8', newline='\n') as handle:
            json.dump(value, handle, ensure_ascii=False, allow_nan=False, sort_keys=True)
            handle.write('\n')
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _read_json(path: Path) -> dict:
    with path.open(encoding='utf-8') as handle:
        result = json.load(handle)
    if not isinstance(result, dict):
        raise ValueError(f'{_relative(path)} 必须是 JSON 对象')
    return result


def _failure(job: dict, message: str, *, error_type: str = 'WorkerError') -> dict:
    """失败也绑定提交身份，绝不携带可被误发布的成功指标或媒体。"""
    return {**job, 'status': 'failed', 'validation': None, 'media': [],
            'error': {'type': error_type, 'message': message}, 'finished_ns': time.time_ns()}


def _jobs(queue_dir: Path, *, include_superseded: bool = False) -> list[dict]:
    jobs = [_read_json(path) for path in (queue_dir / 'jobs').glob('step_*/job.json')]
    if not include_superseded:
        jobs = [job for job in jobs if not (contained_path(job['job_dir']) / 'superseded.json').exists()]
    return sorted(jobs, key=lambda item: (item['submitted_ns'], item['snapshot_id']))


def _pending_jobs(queue_dir: Path, *, latest_first: bool = False) -> list[dict]:
    """只排序尚无终态、且未被恢复位置作废的任务，不修改任何队列凭据。

    默认沿用提交时间 FIFO。显式优先最新时按训练进度降序，同进度再按
    提交时间与快照身份排序；历史任务仍在原目录，排空时照常补算。
    快照 hash、EMA 和完整验证仍由 process_job 按原协议检查，排序不是验收。
    """
    pending = [job for job in _jobs(queue_dir)
               if not (contained_path(job['job_dir']) / 'result.json').exists()]
    if latest_first:
        pending.sort(key=lambda job: (tuple(job[key] for key in _POSITION),
                                     job['submitted_ns'], job['snapshot_id']), reverse=True)
    return pending


def _check_cpu_tree(value: Any) -> None:
    """拒绝调用者误交 GPU/带图张量，避免 submit 隐式同步训练显卡。"""
    if isinstance(value, torch.Tensor):
        if value.device.type != 'cpu' or value.requires_grad or value.grad_fn is not None:
            raise ValueError('异步验证快照必须是独立、无计算图的 CPU 张量')
    elif isinstance(value, dict):
        for item in value.values():
            _check_cpu_tree(item)
    elif isinstance(value, (tuple, list)):
        for item in value:
            _check_cpu_tree(item)


def _weights_sha256(model: dict, ema: dict | None) -> str:
    """按键、dtype、形状和原始字节绑定两份权重，独立于 torch.save 容器布局。"""
    digest = hashlib.sha256()
    for label, weights in (('model', model), ('ema', ema)):
        digest.update(label.encode('ascii'))
        if weights is None:
            digest.update(b'none')
            continue
        for name in sorted(weights):
            tensor = weights[name]
            if not isinstance(tensor, torch.Tensor) or tensor.device.type != 'cpu':
                raise ValueError('内容摘要只接受 CPU 权重张量')
            header = json.dumps([name, str(tensor.dtype), list(tensor.shape)], ensure_ascii=False).encode('utf-8')
            digest.update(len(header).to_bytes(8, 'big'))
            digest.update(header)
            digest.update(tensor.detach().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def publish_result(result: dict, monitor) -> dict:
    """主线复用现有 writer 发布原指标/媒体；flush 成功后才记录 published。

    返回失败任务时不写事件。不修改传入的 validation，不代替主线更新 last_validation。
    published 是成功提交凭据；delivered 仅表示曾交付，异常后仍能从磁盘重试。
    """
    import numpy as np
    directory = contained_path(result['job_dir'])
    if (directory / 'superseded.json').exists():
        raise ValueError('该验证快照已被恢复位置 superseded，禁止发布')
    job = _read_json(directory / 'job.json')
    _check_result(result, job)
    if result['status'] != 'passed':
        return {'snapshot_id': job['snapshot_id'], 'status': 'failed', 'error': result['error']}
    if (directory / 'published.json').exists():
        return _read_json(directory / 'published.json')
    if not job.get('tensorboard', True):
        receipt = {'snapshot_id': job['snapshot_id'], 'status': 'disabled', 'step': job['step']}
        _atomic_json(directory / 'published.json', receipt)
        return receipt
    if monitor is None:
        raise ValueError('发布成功验证需要已打开的原 TensorBoard monitor')
    validation = result['validation']
    routes = {name: validation[name] for name in (
        'posterior', 'prior_coarse', 'prior', 'variance', 'observed_conditions', 'predicted_conditions')
              if name in validation}
    monitor.log_validation(validation['objective_batch_means'], job['step'], routes=routes)
    for media in result.get('media', []):
        with np.load(contained_path(media['path']), allow_pickle=False) as stored:
            arrays = {key: stored[key] for key in stored.files}
        if media['kind'] == 'acoustic_preview':
            arrays['sample_rate'] = int(arrays['sample_rate'].item())
            arrays['flow_active'] = bool(arrays['flow_active'].item())
            monitor.log_acoustic_preview(media['tag'], job['step'], **arrays)
        elif media['kind'] == 'preview':
            arrays['sample_rate'] = int(arrays['sample_rate'].item())
            monitor.log_preview(media['tag'], job['step'], **arrays)
        elif media['kind'] == 'image':
            monitor.log_image(media['tag'], arrays['image'], job['step'])
        else:
            monitor.log_spectrogram_pair(media['tag'], arrays['reference_mel'], arrays['generated_mel'], job['step'])
    monitor.flush()
    receipt = {'status': 'published', 'snapshot_id': job['snapshot_id'], 'step': job['step'],
               'published_ns': time.time_ns()}
    _atomic_json(directory / 'published.json', receipt)
    return receipt


def validate_checkpoint_evidence(payload: dict, reference=None) -> dict:
    """冻结教师读取异步独立证据，核对 checkpoint 与快照同进度、同权重、同契约。

    reference 可为 submit 返回的 job、任务目录相对路径或其 result.json；省略时
    从 payload.validation.snapshot 提取。缺结果/失败/摘要不匹配均明确抛错。
    不改变 payload，也不修改原 checkpoint 中诚实保存的 pending 状态。
    """
    from utils.checkpoint import stable_hash
    from basics.config import config_from_dict
    pending = payload.get('validation')
    if (not isinstance(pending, dict) or pending.get('status') != 'pending'
            or pending.get('mode') != 'async' or pending.get('reason') != 'queued'):
        raise ValueError('独立验证证据仅适用于 status=pending/mode=async/reason=queued 的 checkpoint')
    if reference is None:
        reference = pending.get('snapshot')
    if isinstance(reference, dict):
        directory = contained_path(reference['job_dir'])
    elif isinstance(reference, (str, Path)):
        directory = contained_path(reference)
        if directory.is_file():
            directory = directory.parent
    else:
        raise ValueError('pending checkpoint 缺少独立验证 snapshot 参考')
    if (directory / 'superseded.json').exists():
        raise ValueError('独立验证快照已被恢复位置 superseded')
    job = _read_json(directory / 'job.json')
    if isinstance(reference, dict) and any(reference.get(key) != job[key] for key in _IDENTITY):
        raise ValueError('checkpoint 中的 snapshot 引用与任务身份不符')
    result = _read_json(directory / 'result.json')
    _check_result(result, job)
    if result['status'] != 'passed':
        raise ValueError(f'独立验证未通过：{result.get("error")}')
    if file_sha256(directory / 'snapshot.pt') != job['snapshot_sha256']:
        raise ValueError('独立验证快照 SHA256 不匹配')
    snapshot = torch.load(directory / 'snapshot.pt', map_location='cpu', weights_only=True)
    progress = payload.get('progress')
    snapshot_progress = snapshot.get('progress')
    if snapshot.get('snapshot_id') != job['snapshot_id']:
        raise ValueError('独立验证快照内部 snapshot_id 与任务不符')
    if (not isinstance(progress, dict) or not isinstance(snapshot_progress, dict)
            or type(payload.get('step')) is not int or payload['step'] != job['step']
            or any(type(container.get(key)) is not int or container[key] != job[key]
                   for container in (progress, snapshot_progress, pending) for key in _POSITION)):
        raise ValueError('checkpoint 进度与独立验证不符')
    expected_branch = 'ema' if snapshot['ema'] is not None else 'model'
    if result['validation'].get('weights') != expected_branch:
        raise ValueError('验证实际权重分支与快照 EMA/model 不符')
    if (_weights_sha256(payload['model'], payload['ema']) != result.get('weights_sha256')
            or _weights_sha256(snapshot['model'], snapshot['ema']) != result.get('weights_sha256')):
        raise ValueError('checkpoint 模型/EMA 与独立验证权重不符')
    # 只对可补齐新默认的生效配置作归一化；原 teacher metadata 必须逐项原样一致。
    if stable_hash(config_from_dict(payload['config']).to_dict()) != stable_hash(
            config_from_dict(snapshot['config']).to_dict()):
        raise ValueError('checkpoint config 与独立验证快照不符')
    if stable_hash(payload['metadata']) != stable_hash(snapshot['metadata']):
        raise ValueError('checkpoint metadata 与独立验证快照不符')
    required_tables = {'vocabulary', 'speakers', 'languages'}
    tables = snapshot.get('tables')
    if (not isinstance(tables, dict) or set(tables) != required_tables
            or any(not isinstance(tables[name], dict) or not tables[name] for name in required_tables)
            or any(payload.get(name) != tables[name] for name in required_tables)
            or ('tables' in payload and payload['tables'] != tables)):
        raise ValueError('checkpoint 映射表与独立验证不符')
    return deepcopy(result['validation'])


def _check_result(result: dict, job: dict) -> None:
    """只接受完整身份及进度一致的回执，保护主进程免受错步结果污染。"""
    if any(result.get(key) != job[key] for key in _IDENTITY):
        raise ValueError('验证结果 snapshot_id/step/hash 与提交快照不匹配')
    status, validation = result.get('status'), result.get('validation')
    if status == 'passed':
        if (not isinstance(validation, dict) or validation.get('status') != 'passed'
                or any(validation.get(key) != job[key] for key in _POSITION)):
            raise ValueError('验证指标的进度与提交快照不匹配')
        for media in result.get('media', []):
            if media.get('step') != job['step'] or media.get('kind') not in (
                    'preview', 'acoustic_preview', 'spectrogram_pair', 'image'):
                raise ValueError('试听的步数或类型不匹配')
            path = contained_path(media['path'])
            if not path.is_relative_to(contained_path(job['job_dir']) / 'media') or not path.is_file():
                raise ValueError('试听文件不存在或超出当前快照目录')
            if file_sha256(path) != media.get('sha256'):
                raise ValueError('试听文件校验值不匹配')
    elif status == 'failed':
        if validation is not None or result.get('media') or not result.get('error'):
            raise ValueError('失败回执不能携带成功指标或试听')
    else:
        raise ValueError('验证回执没有明确的 passed/failed 状态')


class AsyncValidationManager:
    """单消费者、磁盘排队的CPU或显式CUDA验证管理器。

    snapshot 必须提供 model/ema/config/tables/metadata/progress/exposure。
    可选 ema_state 与 media_due。所有模型值在返回前已独立复制并写入磁盘。
    poll 每个实例内只交付一次；未交付任务可由同一 output_dir 的新实例恢复。
    结果保留在任务目录供审计，delivered.json 表示已交付主进程而非 TB 已提交。
    """

    def __init__(self, output_dir: str | Path, *, device: str = 'cpu', cpu_threads: int = 4):
        device = 'cuda:0' if str(device) == 'cuda' else str(device)
        if device not in ('cpu', 'cuda:0'):
            raise ValueError('异步验证设备只允许 cpu、cuda 或 cuda:0')
        if type(cpu_threads) is not int or cpu_threads < 1:
            raise ValueError('cpu_threads 必须是正整数')
        self.output_dir = contained_path(output_dir)
        self.queue_dir = self.output_dir / 'async_validation'
        (self.queue_dir / 'jobs').mkdir(parents=True, exist_ok=True)
        self.device, self.cpu_threads = device, cpu_threads
        self.session_id = uuid.uuid4().hex
        self._process: subprocess.Popen | None = None
        self._closed = False
        self._released = False
        self._submitted_ns = time.time_ns()
        _atomic_json(self.queue_dir / 'writer.json', {'session_id': self.session_id,
            'owner_pid': os.getpid(), 'released': False})
        self._known = {job['snapshot_id']: job for job in _jobs(self.queue_dir)
                       if not (contained_path(job['job_dir']) / 'published.json').exists()}
        self._delivered: set[str] = set()
        self.historical_failures: list[dict] = []
        self._resume_position: tuple[int, ...] | None = None
        # 惰性启动给恢复方留下 resume_cutoff 的明确事务边界，构造时不抢跑旧任务。

    def submit(self, snapshot: dict) -> dict:
        """原子发布新任务；不会等待消费者、队列空位或 subprocess.wait。"""
        if self._closed:
            raise RuntimeError('AsyncValidationManager 已关闭，不能提交新任务')
        required = {'model', 'ema', 'config', 'tables', 'metadata', 'progress', 'exposure'}
        if not isinstance(snapshot, dict) or not required.issubset(snapshot):
            raise ValueError(f'snapshot 缺少字段：{sorted(required - set(snapshot or {}))}')
        position = snapshot['progress']
        if not isinstance(position, dict) or any(type(position.get(key)) is not int or position[key] < 0
                                                 for key in _POSITION):
            raise ValueError('progress 必须包含非负整数 step/microstep/seen_microbatches')
        if 'step' in snapshot and snapshot['step'] != position['step']:
            raise ValueError('snapshot.step 与 progress.step 不一致')
        for name in ('model', 'config', 'tables', 'metadata', 'exposure'):
            if not isinstance(snapshot[name], dict):
                raise ValueError(f'snapshot.{name} 必须是字典')
        if not snapshot['model'] or (snapshot['ema'] is not None and not isinstance(snapshot['ema'], dict)):
            raise ValueError('model 不能为空，ema 必须是权重字典或 None')
        if 'media_due' in snapshot and type(snapshot['media_due']) is not bool:
            raise ValueError('media_due 必须是布尔值')
        _check_cpu_tree(snapshot)
        # 二次 CPU 复制隔离调用者之后对缓冲区的原地更新，队列不持有训练张量。
        payload = cpu_tree(snapshot)
        step = position['step']
        snapshot_id = f'step_{step:012d}_{uuid.uuid4().hex}'
        payload['snapshot_id'] = snapshot_id
        temporary = self.queue_dir / 'jobs' / f'.{snapshot_id}.tmp'
        destination = self.queue_dir / 'jobs' / snapshot_id
        temporary.mkdir()
        try:
            with (temporary / 'snapshot.pt').open('xb') as handle:
                torch.save(payload, handle)
                handle.flush()
                os.fsync(handle.fileno())
            self._submitted_ns = max(time.time_ns(), self._submitted_ns + 1)
            job = {'schema_version': 1, 'snapshot_id': snapshot_id,
                   **{key: position[key] for key in _POSITION},
                   'snapshot_sha256': file_sha256(temporary / 'snapshot.pt'),
                   'job_dir': _relative(destination), 'log_path': _relative(destination / 'worker.log'),
                   'status': 'queued', 'submitted_ns': self._submitted_ns,
                   'tensorboard': bool(payload['config'].get('training', {}).get('tensorboard', True))}
            _atomic_json(temporary / 'job.json', job)
            os.replace(temporary, destination)
        except BaseException:
            # 只回收本次尚未发布的专用临时目录，已接受任务从不被覆盖/删除。
            import shutil
            shutil.rmtree(temporary, ignore_errors=True)
            raise
        self._known[snapshot_id] = deepcopy(job)
        self._ensure_worker()
        return deepcopy(job)

    def _ensure_worker(self) -> None:
        """启动命令固定为当前真实解释器的模块入口；这里不做阻塞等待。"""
        if self._process is not None:
            code = self._process.poll()
            if code is None:
                return
            self._process = None
            marked = False
            for job in self._known.values():
                directory = contained_path(job['job_dir'])
                if ((directory / 'running.json').exists() and not (directory / 'result.json').exists()
                        and _read_json(directory / 'running.json').get('session_id') == self.session_id):
                    # Windows venv redirector 的 Popen.pid 可能不是实际解释器 PID，
                    # 因此用传给消费者的会话身份绑定中断任务，不能误伤尚未运行的队列。
                    _atomic_json(directory / 'result.json', _failure(job, f'验证子进程异常退出，exit_code={code}'))
                    with contained_path(job['log_path']).open('a', encoding='utf-8') as log:
                        log.write(f'验证子进程异常退出，exit_code={code}\n')
                    marked = True
            if code and not marked and self.pending():
                for job in self._known.values():
                    directory = contained_path(job['job_dir'])
                    if not (directory / 'result.json').exists():
                        _atomic_json(directory / 'result.json', _failure(job,
                            f'验证消费者启动/执行失败，exit_code={code}；见 service_{self.session_id}.log'))
        late = self._released and not (self.queue_dir / f'publication_error_{self.session_id}.json').exists() and any((contained_path(job['job_dir']) / 'result.json').exists()
                    and not (contained_path(job['job_dir']) / 'published.json').exists()
                    and _read_json(contained_path(job['job_dir']) / 'result.json').get('status') == 'passed'
                    for job in self._known.values())
        if not self.pending() and not late:
            return
        environment = dict(os.environ)
        environment.update(OMP_NUM_THREADS=str(self.cpu_threads),
                           MKL_NUM_THREADS=str(self.cpu_threads), OPENBLAS_NUM_THREADS=str(self.cpu_threads),
                           PYTHONUTF8='1', PYTHONIOENCODING='utf-8', PYTHONDONTWRITEBYTECODE='1')
        # CPU评估隐藏CUDA；显式GPU评估沿用用户设备掩码，不能被旧CPU默认值覆盖。
        if self.device == 'cpu':
            environment['CUDA_VISIBLE_DEVICES'] = ''
        # 训练进程可能来自 torchrun；独立评估不能继承其通信组身份或初始化锁。
        for name in ('RANK', 'LOCAL_RANK', 'WORLD_SIZE', 'LOCAL_WORLD_SIZE', 'MASTER_ADDR', 'MASTER_PORT',
                     'CHAOS_DISTRIBUTED_INIT', 'TORCHELASTIC_RUN_ID'):
            environment.pop(name, None)
        command = self._worker_command()
        try:
            with (self.queue_dir / f'service_{self.session_id}.log').open('ab') as log:
                self._process = subprocess.Popen(command, cwd=PROJECT_ROOT, env=environment,
                    stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                    creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0,
                    close_fds=True)
        except Exception as error:
            for job in self._known.values():
                path = contained_path(job['job_dir']) / 'result.json'
                if not path.exists():
                    _atomic_json(path, _failure(job, str(error), error_type=type(error).__name__))
            raise RuntimeError('异步验证消费者启动失败；失败任务已留存回执') from error

    def _worker_command(self) -> list[str]:
        """生产入口固定；测试子类可替换成同样真实运行的慢消费者夹具。"""
        # 仅执行资源和待算顺序可由独立侧文件调整；模型配置、样本、目标、
        # 快照内容及失败保护均不变。没有侧文件时保留原先的四线程/FIFO行为。
        path = self.queue_dir / 'execution_policy.json'
        policy = _read_json(path) if path.exists() else {}
        if policy and (set(policy) != {'schema_version', 'cpu_threads', 'latest_first'}
                       or policy['schema_version'] != 1
                       or type(policy['cpu_threads']) is not int or policy['cpu_threads'] < 1
                       or type(policy['latest_first']) is not bool):
            raise ValueError('异步验证执行策略无效；只允许版本、CPU线程数和最新优先开关')
        command = [sys.executable, '-m', 'scripts.validate_snapshot', '--queue', _relative(self.queue_dir),
                   '--device', self.device, '--cpu-threads', str(policy.get('cpu_threads', self.cpu_threads)),
                   '--owner-pid', str(os.getpid()), '--session-id', self.session_id]
        if policy.get('latest_first', False):
            command.append('--latest-first')
        return command

    def poll(self) -> list[dict]:
        """非阻塞收割；不触碰 TB/训练状态，错身份结果降级成明确失败回执。"""
        self._ensure_worker()
        completed = []
        for job in sorted(self._known.values(), key=lambda item: item['submitted_ns']):
            if (job['snapshot_id'] in self._delivered
                    or (contained_path(job['job_dir']) / 'superseded.json').exists()):
                continue
            directory = contained_path(job['job_dir'])
            if not (directory / 'result.json').exists():
                continue
            try:
                result = _read_json(directory / 'result.json')
                _check_result(result, job)
            except Exception as error:
                result = _failure(job, str(error), error_type='ResultBindingError')
                _atomic_json(directory / 'rejected_result.json', result)
                # 拒绝的原始结果仍可审计；规范 result 改为绑定本任务的失败，
                # 后续自动发布不会把损坏文件重新当作成功结果。
                original = directory / 'invalid_result.json'
                if not original.exists():
                    original.write_bytes((directory / 'result.json').read_bytes())
                _atomic_json(directory / 'result.json', result)
            _atomic_json(directory / 'delivered.json', {'snapshot_id': job['snapshot_id'],
                                                       'delivered_ns': time.time_ns()})
            self._delivered.add(job['snapshot_id'])
            if (result['status'] == 'failed' and self._resume_position is not None
                    and tuple(job[key] for key in _POSITION) < self._resume_position
                    and result['error'].get('type') != 'ResultBindingError'):
                # 旧消费者可能在新训练恢复之后才交出失败。其原始失败继续
                # 留在队列中；仅返回副本携带历史标志，原结果不改写。
                self._preserve_historical_failure(job, result, self._resume_position)
                result = {**result, 'historical_failure_preserved': True}
            completed.append(result)
        return completed

    def pending(self) -> int:
        """返回尚无终态回执的任务数；已完成但未 poll 的任务单独列于 state。"""
        return sum(not (contained_path(job['job_dir']) / 'result.json').exists()
                   and not (contained_path(job['job_dir']) / 'superseded.json').exists()
                   for job in self._known.values())

    def resume_cutoff(self, position) -> list[dict]:
        """首次收割前处理恢复边界；旧失败留证，新失败仍交由训练器拦截。

        比恢复点更早、且在此次恢复前已经失败的验证属于历史失败，不是新
        训练的结果。原 snapshot/result 与失败状态全部保留，并另记恢复确认；
        不重试、不标成通过、不发布成功指标。等于或晚于恢复点的任务、
        身份损坏的结果均不在此范围，仍按原规则导致明确失败。
        """
        if isinstance(position, dict):
            cutoff = tuple(position[key] for key in _POSITION)
        else:
            cutoff = tuple(position)
        if len(cutoff) != 3 or any(type(value) is not int or value < 0 for value in cutoff):
            raise ValueError('恢复位置必须为三个非负整数 step/microstep/seen_microbatches')
        self._resume_position = cutoff
        superseded = []
        for job in _jobs(self.queue_dir, include_superseded=True):
            if tuple(job[key] for key in _POSITION) > cutoff:
                _atomic_json(contained_path(job['job_dir']) / 'superseded.json',
                    {'status': 'superseded', 'snapshot_id': job['snapshot_id'],
                     'resume_cutoff': dict(zip(_POSITION, cutoff)), 'marked_ns': time.time_ns()})
                self._known.pop(job['snapshot_id'], None)
                superseded.append(deepcopy(job))
            elif tuple(job[key] for key in _POSITION) < cutoff:
                directory = contained_path(job['job_dir'])
                result_path = directory / 'result.json'
                if not result_path.exists():
                    continue
                result = _read_json(result_path)
                # 先核完整回执身份；不能借“历史失败”绕过错步或损坏回执。
                _check_result(result, job)
                if (result['status'] != 'failed'
                        or result['error'].get('type') == 'ResultBindingError'):
                    continue
                self._preserve_historical_failure(job, result, cutoff)
                self._known.pop(job['snapshot_id'], None)
        return superseded

    def _preserve_historical_failure(self, job, result, cutoff):
        directory = contained_path(job['job_dir'])
        receipt = {'status': 'historical_failure_preserved_not_accepted',
            'snapshot_id': job['snapshot_id'], 'error': deepcopy(result['error']),
            'result_sha256': file_sha256(directory / 'result.json'),
            'resume_cutoff': dict(zip(_POSITION, cutoff)),
            'acknowledged_ns': time.time_ns(), 'retried': False}
        target = directory / 'historical_failure.json'
        if not target.exists():
            _atomic_json(target, receipt)
        self.historical_failures.append(receipt)

    @property
    def state(self) -> dict:
        pending = self.pending()
        completed = sum((contained_path(job['job_dir']) / 'result.json').exists()
                        and job['snapshot_id'] not in self._delivered for job in self._known.values())
        return {'closed': self._closed, 'pending': pending, 'completed_unpolled': completed,
                'delivered': len(self._delivered),
                'worker_pid': self._process.pid if self._process is not None and self._process.poll() is None else None,
                'queue_dir': _relative(self.queue_dir)}

    @property
    def status(self) -> dict:
        """为集成方提供同一份可读状态别名，返回值不能改写内部状态。"""
        return self.state

    def close(self, wait: bool = False) -> None:
        """默认立即返回，独立消费者继续排空磁盘队列；显式 wait 才等待完成。"""
        if type(wait) is not bool:
            raise ValueError('wait 必须为布尔值')
        self._closed = True
        self._ensure_worker()
        _atomic_json(self.queue_dir / f'close_{self.session_id}.json', {'drain': True, 'wait': wait})
        if wait:
            while True:
                if self._process is not None:
                    self._process.wait()
                self._ensure_worker()
                if not self.pending() and (self._process is None or self._process.poll() is not None):
                    break

    def writer_released(self) -> None:
        """主线必须在关闭原 TB writer 后调用，允许子进程接管未发布的晚到事件。"""
        self._released = True
        _atomic_json(self.queue_dir / f'writer_released_{self.session_id}.json',
                     {'released_ns': time.time_ns(), 'owner_pid': os.getpid()})
        state = _read_json(self.queue_dir / 'writer.json')
        if state['session_id'] == self.session_id:
            _atomic_json(self.queue_dir / 'writer.json', {**state, 'released': True})
        self._ensure_worker()

    def release_writer(self) -> None:
        """保留早期集成说明中的同义接口。"""
        self.writer_released()

