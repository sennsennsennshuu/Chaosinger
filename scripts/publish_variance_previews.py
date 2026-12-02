"""给已在运行的旧 VAR 进程补 TensorBoard 图像，按原快照步号写入原 run。"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import time

from utils.checkpoint import contained_path, file_sha256


def _event_name(job, group):
    # 使用原提交时间排序，新训练恢复时的 purge 仍可剔除恢复点以后的媒体。
    return f'events.out.tfevents.{job["submitted_ns"] // 10**9}.{group}.{job["snapshot_id"]}'


class _PreviewImages:
    """按标签选择要补写的族，计数以实际写入事件为准。"""

    def __init__(self, monitor, *, vocal_only):
        self.monitor = monitor
        self.vocal_only = vocal_only
        self.images = 0

    def media_due(self, step):
        return self.monitor.media_due(step)

    def log_image(self, tag, image, step):
        if ('/vocal/' in tag) == self.vocal_only:
            self.monitor.log_image(tag, image, step)
            self.images += 1


def publish(output_dir, *, from_step, media_every, cpu_threads, still_current, vocal_only=False):
    import torch

    from scripts.validate_snapshot import _consumer_lock, evaluate_snapshot
    from training.async_validation import _POSITION, _check_result, _jobs, _read_json, _weights_sha256
    from training.tensorboard import TensorBoardMonitor

    queue, log_dir = output_dir / 'async_validation', output_dir / 'tensorboard'
    group = 'variance_vocal_preview' if vocal_only else 'variance_preview'
    with _consumer_lock(queue, lock_name=f'.{group}.lock') as acquired:
        if not acquired:
            raise RuntimeError(f'当前 run 已有 {group} 发布器')
        for job in _jobs(queue):
            if not still_current():
                return
            # 当前实验的配置快照绑定媒体频率，先跳过只产出标量的验证节点。
            if (job['step'] < from_step or job['step'] % media_every or job['microstep']
                    or not job.get('tensorboard', True)):
                continue
            directory = contained_path(job['job_dir'])
            destination = log_dir / _event_name(job, group)
            # 独立文件本身就是一次原子提交，每个快照至多有一份。
            if destination.exists() or not (directory / 'published.json').is_file():
                continue
            result = _read_json(directory / 'result.json')
            _check_result(result, job)
            if result['status'] != 'passed' or result['validation'].get('task') != 'variance':
                continue
            # 新快照已携带这一组图时，沿用原异步发布事件，避免同一步重复。
            if any(('/vocal/' in item['tag']) == vocal_only for item in result.get('media', ())):
                continue
            path = directory / 'snapshot.pt'
            if file_sha256(path) != job['snapshot_sha256']:
                raise ValueError('用于补图的快照校验值不匹配')
            snapshot = torch.load(path, map_location='cpu', weights_only=True)
            settings = snapshot['config']['training']
            if (snapshot.get('snapshot_id') != job['snapshot_id']
                    or any(snapshot['progress'][key] != job[key] for key in _POSITION)
                    or contained_path(settings['output_dir']) != output_dir
                    or _weights_sha256(snapshot['model'], snapshot['ema']) != result['weights_sha256']):
                raise ValueError('用于补图的快照进度、权重或原 run 绑定不符')
            if settings['tensorboard_media_interval'] != media_every:
                raise ValueError('用于补图的快照与实验媒体频率不一致')
            if not settings.get('num_valid_plots', 0) or not snapshot.get('media_due', True):
                continue
            with TemporaryDirectory(prefix='.variance_preview_', dir=queue) as staging:
                with TensorBoardMonitor(staging, media_every=media_every) as monitor:
                    views = _PreviewImages(monitor, vocal_only=vocal_only)
                    summary, _ = evaluate_snapshot(snapshot, job, cpu_threads=cpu_threads,
                                                   variance_preview_monitor=views)
                if not views.images:
                    raise RuntimeError('验证快照没有生成所选预览图')
                if not still_current() or (directory / 'superseded.json').exists():
                    return
                event, = Path(staging).glob('events.out.tfevents.*')
                os.replace(event, destination)
            print(json.dumps({'status': 'published', **summary, 'snapshot_id': job['snapshot_id'],
                              'images': views.images, 'event': destination.name},
                             ensure_ascii=False), flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', required=True)
    parser.add_argument('--from-step', type=int, required=True)
    parser.add_argument('--cpu-threads', type=int, default=2)
    parser.add_argument('--follow-owner', action='store_true')
    parser.add_argument('--vocal-only', action='store_true', help='只向旧训练的原 run 补写声乐参数图')
    args = parser.parse_args(argv)
    if args.from_step < 1 or args.cpu_threads < 1:
        parser.error('from-step 和 cpu-threads 必须为正整数')
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    from scripts.validate_snapshot import _owner_alive
    from training.async_validation import _read_json

    from basics.config import load_config
    output_dir = contained_path(args.output_dir)
    config = load_config((Path(args.output_dir) / 'config.yaml').as_posix())
    if config.task != 'variance' or contained_path(config.training.output_dir) != output_dir:
        parser.error('output-dir 必须是当前 VAR 实验目录')
    if not config.training.tensorboard or not config.training.num_valid_plots:
        return 0
    media_every = config.training.tensorboard_media_interval
    writer_path = output_dir / 'async_validation' / 'writer.json'
    writer = _read_json(writer_path) if args.follow_owner else None

    def still_current():
        # 进程换代时结束补图，新版训练会从自己的异步快照自动发布媒体。
        if writer is None:
            return True
        return (_read_json(writer_path) == writer and not writer['released']
                and _owner_alive(writer['owner_pid']))

    while still_current():
        publish(output_dir, from_step=args.from_step, media_every=media_every,
                cpu_threads=args.cpu_threads, still_current=still_current, vocal_only=args.vocal_only)
        if writer is None:
            break
        time.sleep(15)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
