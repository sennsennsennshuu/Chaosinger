"""增量生成仅保留训练 Scalar 与当前预览的 ACO TensorBoard 展示目录。"""
from __future__ import annotations

import argparse
import json
import time

from scripts.validate_snapshot import _consumer_lock
from training.tensorboard_view import AcousticEventView
from utils.checkpoint import contained_path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--poll-seconds', type=float, default=5.)
    parser.add_argument('--once', action='store_true')
    args = parser.parse_args(argv)
    if not 1 <= args.poll_seconds <= 60:
        parser.error('轮询间隔须在 1 到 60 秒之间')
    source, destination = contained_path(args.source), contained_path(args.out)
    if not source.is_dir():
        parser.error('原事件目录不存在')
    destination.mkdir(parents=True, exist_ok=True)
    with _consumer_lock(destination, lock_name='.mirror.lock') as acquired:
        if not acquired:
            raise RuntimeError('同一展示目录已有镜像进程')
        view = AcousticEventView(source, destination)
        while True:
            report = view.sync()
            if report['scanned'] or args.once:
                print(json.dumps(report, ensure_ascii=False), flush=True)
            if args.once:
                return 0
            time.sleep(args.poll_seconds)


if __name__ == '__main__':
    raise SystemExit(main())
