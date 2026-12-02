"""为已有 ACO/VAR 实验原子设置断点保留规则；不删除文件或改写训练状态。"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--exp_name', required=True, help='已有实验名，仍在原 run 内生效')
    parser.add_argument('--keep', type=int, default=5, help='最近完整提交次数，包含 latest')
    parser.add_argument('--permanent-start', type=int, default=10000)
    parser.add_argument('--permanent-interval', type=int, default=10000,
                        help='永久里程碑间隔，0 表示关闭；0 步不作永久点')
    args = parser.parse_args(argv)
    from basics.config import PROJECT_ROOT
    if Path.cwd().resolve() != PROJECT_ROOT:
        raise ValueError('请在项目根目录执行')
    from scripts.experiments import experiment_directory
    from utils.checkpoint import CheckpointManager
    directory = experiment_directory(args.exp_name)
    if not (directory / 'config.yaml').is_file():
        raise FileNotFoundError('目标不是已有配置快照的实验')
    manager = CheckpointManager(directory.relative_to(PROJECT_ROOT).as_posix())
    policy = manager.set_retention(args.keep, args.permanent_start, args.permanent_interval)
    print(json.dumps({'policy': policy, 'path': (directory / 'retention.json').relative_to(PROJECT_ROOT).as_posix(),
                      'effective': 'next_successful_checkpoint_commit_with_current_manager_code',
                      'checkpoint_bytes_modified': False, 'files_deleted': 0}, ensure_ascii=False), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
