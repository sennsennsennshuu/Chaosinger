"""独立发布 ACO 正式快照媒体，同 run 写入，支持 CPU 或互斥排队的 GPU。"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import time

from utils.checkpoint import contained_path, file_sha256


class _PreviewMonitor:
    """显式允许首次补图例外；不修改旧快照中的 4000 步媒体配置。"""

    image_previews_enabled = True

    def __init__(self, monitor, *, initial_step):
        self.monitor, self.initial_step = monitor, initial_step
        self.images = self.previews = 0
        self.details = []

    def media_due(self, step):
        return step == self.initial_step or self.monitor.media_due(step)

    def log_acoustic_preview(self, *args, **kwargs):
        details = self.monitor.log_acoustic_preview(*args, **kwargs)
        self.details.append(details)
        self.previews += 1

    def log_spectrogram_pair(self, *args, **kwargs):
        self.monitor.log_spectrogram_pair(*args, **kwargs)
        self.images += 1

    def log_image(self, *args, **kwargs):
        self.monitor.log_image(*args, **kwargs)
        self.images += 1


def _current_validation(directory, job, weights_sha256):
    """重读磁盘终态，严格校验后返回结果及是否应让完整验证负责媒体。"""
    from training.async_validation import _check_result, _read_json

    path = directory / 'result.json'
    result = _read_json(path) if path.is_file() else None
    if result is None:
        return None, False
    # 包括媒体文件摘要在内的原协议校验不能因只检查状态而被绕开。
    _check_result(result, job)
    if result['status'] != 'passed':
        return result, True
    if result.get('weights_sha256') != weights_sha256:
        raise ValueError('ACO 媒体快照与原验证权重摘要不一致')
    return result, (result['validation'].get('task') != 'acoustic' or
                    any(item['kind'] == 'acoustic_preview' for item in result.get('media', ())))


def publish(output_dir, *, from_step, initial_step, media_every, cpu_threads, still_current,
            device='cpu'):
    """每份已提交快照独立提交媒体，完整验证结果与媒体完成状态分别记录。

    全量验证可能落后于正式训练，因此图片和试听只依赖已原子提交、
    身份与 SHA 均正确的快照；尚无完整验证结果时明确记录 pending，绝不
    伪造 passed 或写入验证 Scalars。已有失败结果仍然拒绝发布。GPU 媒体
    按每份快照使用主线的共享设备锁；缺省 CPU 保留原 evaluator 调用约定。
    """
    device = 'cuda:0' if device == 'cuda' else device
    if device not in ('cpu', 'cuda:0'):
        raise ValueError('ACO 媒体设备仅支持 cpu、cuda:0 或 cuda')
    import torch
    from scripts.validate_snapshot import _consumer_lock, evaluate_snapshot
    if device != 'cpu':
        # 由主线实现同一把 GPU 消费者锁，不能另建媒体专用 GPU 锁。
        from scripts.validate_snapshot import evaluation_device_lock
    from training.async_validation import (_POSITION, _atomic_json, _jobs, _weights_sha256)
    from training.tensorboard import TensorBoardMonitor

    queue, log_dir = output_dir / 'async_validation', output_dir / 'tensorboard'
    # 新运行尚无任何事件时也能独立发布媒体，不依赖训练 writer 先建目录。
    log_dir.mkdir(parents=True, exist_ok=True)
    with _consumer_lock(queue, lock_name='.acoustic_preview.lock') as acquired:
        if not acquired:
            raise RuntimeError('当前 ACO run 已有媒体补写进程')
        for job in _jobs(queue):
            if not still_current():
                return
            initial = initial_step is not None and job['step'] == initial_step
            if (job['step'] < from_step or (not initial and job['step'] % media_every)
                    or job['microstep'] or not job.get('tensorboard', True)):
                continue
            directory = contained_path(job['job_dir'])
            # 幂等键是快照身份；文件时间使用实际补发时间。按提交时间回填文件
            # 会排在续训 SessionLog.START 前，同步后的合法旧步媒体会被误清除。
            suffix = f'.acoustic_preview.{job["snapshot_id"]}'
            if any(log_dir.glob(f'events.out.tfevents.*{suffix}')):
                continue
            path = directory / 'snapshot.pt'
            if file_sha256(path) != job['snapshot_sha256']:
                raise ValueError('ACO 媒体快照 SHA256 不匹配')
            snapshot = torch.load(path, map_location='cpu', weights_only=True)
            settings = snapshot['config']['training']
            if (snapshot.get('snapshot_id') != job['snapshot_id']
                    or any(snapshot['progress'][key] != job[key] for key in _POSITION)
                    or contained_path(settings['output_dir']) != output_dir
                    or snapshot['config']['task'] != 'acoustic'):
                raise ValueError('ACO 媒体快照与原验证权重/进度/run 不一致')
            weights_sha256 = _weights_sha256(snapshot['model'], snapshot['ema'])
            result, skip_media = _current_validation(directory, job, weights_sha256)
            if skip_media:
                continue
            if settings['tensorboard_media_interval'] != media_every:
                raise ValueError('ACO 媒体发布间隔与快照不同')
            with TemporaryDirectory(prefix='.acoustic_preview_', dir=queue) as staging:
                # 每个快照单独申请并释放，供全量验证在媒体完成后继续使用 GPU。
                # CPU 不依赖新锁接口，也不传 device，兼容既有 evaluator/mock。
                with (nullcontext() if device == 'cpu' else
                      evaluation_device_lock(queue, device, priority='media')):
                    if not still_current() or (directory / 'superseded.json').exists():
                        return
                    # 等锁期间全量验证可能已提交终态和媒体，不能沿用排队前的 pending。
                    result, skip_media = _current_validation(directory, job, weights_sha256)
                    if skip_media:
                        continue
                    _atomic_json(directory / 'acoustic_preview_running.json', {
                        'pid': os.getpid(), 'step': job['step'], 'snapshot_id': job['snapshot_id'],
                        'started_ns': time.time_ns(),
                        'validation_status': 'pending' if result is None else 'passed'})
                    print(json.dumps({'status': 'rendering', 'step': job['step'],
                                      'snapshot_id': job['snapshot_id']}, ensure_ascii=False), flush=True)
                    with TensorBoardMonitor(staging, media_every=media_every, task='acoustic') as monitor:
                        view = _PreviewMonitor(monitor, initial_step=initial_step)
                        device_kwargs = {} if device == 'cpu' else {'device': device}
                        summary, _ = evaluate_snapshot(snapshot, job, cpu_threads=cpu_threads,
                            acoustic_preview_monitor=view, **device_kwargs)
                if summary['samples'] != settings['num_valid_plots'] or not view.images:
                    raise RuntimeError('ACO 固定媒体样本未完整生成')
                if settings['val_with_vocoder'] and view.previews != settings['num_valid_plots']:
                    raise RuntimeError('ACO 生成音频未完整生成')
                if not still_current() or (directory / 'superseded.json').exists():
                    return
                event, = Path(staging).glob('events.out.tfevents.*')
                destination = log_dir / f'events.out.tfevents.{time.time_ns() // 10**9}{suffix}'
                receipt = {'status': 'published', **summary, 'snapshot_id': job['snapshot_id'],
                           'snapshot_sha256': job['snapshot_sha256'], 'initial_preview_exception': initial,
                           'regular_media_every': media_every, 'images': view.images + 2 * view.previews,
                           'audio_groups': view.previews, 'audio_files': 3 * view.previews,
                           'audio_group_levels': view.details,
                           'weights_sha256': weights_sha256,
                           'validation_metrics_published': False,
                           'device': device,
                           'event': destination.name, 'event_sha256': file_sha256(event)}
                # 渲染及事件 flush/摘要计算期间也可能落地完整结果；提交前再严格核对。
                # 已有完整媒体时丢弃暂存事件，保留原 writer 的媒体和回执。
                result, skip_media = _current_validation(directory, job, weights_sha256)
                if skip_media:
                    continue
                receipt['validation_status_at_publish'] = 'pending' if result is None else 'passed'
                os.replace(event, destination)
            _atomic_json(directory / 'acoustic_preview_published.json', receipt)
            print(json.dumps(receipt, ensure_ascii=False), flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', required=True)
    parser.add_argument('--from-step', type=int, default=4000)
    parser.add_argument('--initial-step', type=int, help='仅为尚无生成媒体的初次快照补一组试听')
    parser.add_argument('--cpu-threads', type=int, default=2)
    parser.add_argument('--device', choices=('cpu', 'cuda:0', 'cuda'), default='cpu',
                        help='媒体渲染设备；cuda 是 cuda:0 的别名，GPU 按快照互斥排队')
    parser.add_argument('--follow-owner', action='store_true')
    args = parser.parse_args(argv)
    if args.from_step < 1 or args.cpu_threads < 1 or (args.initial_step is not None and args.initial_step < 1):
        parser.error('步号与线程数须为正整数')
    if args.device == 'cpu':
        os.environ['CUDA_VISIBLE_DEVICES'] = ''
    from basics.config import load_config
    from scripts.validate_snapshot import _owner_alive
    from training.async_validation import _read_json

    output_dir = contained_path(args.output_dir)
    config = load_config((Path(args.output_dir) / 'config.yaml').as_posix())
    if config.task != 'acoustic' or contained_path(config.training.output_dir) != output_dir:
        parser.error('必须指定当前 ACO 实验目录')
    writer_path = output_dir / 'async_validation' / 'writer.json'
    writer = _read_json(writer_path) if args.follow_owner else None

    def still_current():
        return writer is None or (_read_json(writer_path) == writer and not writer['released']
                                  and _owner_alive(writer['owner_pid']))

    while still_current():
        # CPU 的 CLI 同样沿用旧 publish 参数，避免破坏已有调用和 mock。
        device_kwargs = {} if args.device == 'cpu' else {'device': args.device}
        publish(output_dir, from_step=min(args.from_step, args.initial_step or args.from_step),
                initial_step=args.initial_step, media_every=config.training.tensorboard_media_interval,
                cpu_threads=args.cpu_threads, still_current=still_current, **device_kwargs)
        if writer is None:
            break
        time.sleep(15)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
