"""生产训练流水线入口：全新 VAR → 验证选优教师 → embedded 缓存 → 全新 ACO。"""
from __future__ import annotations

import argparse
import multiprocessing
from pathlib import Path
import sys
from typing import Sequence


if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """只接受本轮两个新实验；恢复入口必须显式指定，不能自动续接旧实验。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--variance-config', default='configs/variance.yaml')
    parser.add_argument('--acoustic-config', default='configs/acoustic.yaml')
    parser.add_argument('--variance-exp', required=True, help='本轮全新 VAR 实验名')
    parser.add_argument('--acoustic-exp', required=True, help='本轮全新 ACO 实验名')
    parser.add_argument('--out', required=True, help='项目内相对流水线目录，首次必须为空')
    parser.add_argument('--loader-workers', type=int, default=4)
    parser.add_argument('--resume-pipeline', action='store_true',
                        help='只恢复该 out 中已记录的流水线及其新实验 latest')
    parser.add_argument('--verify-relocated-audio', action='store_true',
                        help='跨机恢复缓存准备时，逐录音核原分析库SHA和采样几何；不跳过来源校验')
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """帮助信息不导入模型；后台启动与 SSH 连接由调用方负责。"""
    for stream in (sys.stdout, sys.stderr):
        if callable(getattr(stream, 'reconfigure', None)):
            stream.reconfigure(encoding='utf-8', errors='backslashreplace')
    args = parse_args(argv)
    try:
        from training.pipeline import run_pipeline
        result = run_pipeline(**vars(args))
        print(f"流水线完成：{result['state_path']}", flush=True)
        return 0
    except KeyboardInterrupt:
        print('流水线中断；阶段和子进程身份已记录，恢复必须使用 --resume-pipeline。', file=sys.stderr)
        return 130
    except Exception as error:
        print(f'流水线失败：{type(error).__name__}: {error}', file=sys.stderr, flush=True)
        return 1


if __name__ == '__main__':
    multiprocessing.freeze_support()
    raise SystemExit(main())
