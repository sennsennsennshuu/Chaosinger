"""根据已通过的三臂音质及独立盲听审批，生成显式 Acoustic 目标迁移副本。"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from training.acoustic_repair_migration import adopt_repair


def main(argv: list[str] | None = None) -> int:
    """只接受三个项目内相对路径；正式配置/latest 的切换由主线持锁后另行执行。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--parent', required=True, help='完整正式父 .pt（项目相对路径）')
    parser.add_argument('--admission', required=True, help='已通过的证据审批 JSON（项目相对路径）')
    parser.add_argument('--out', required=True, help='尚不存在的迁移 .pt（同目录生成 .receipt.json）')
    args = parser.parse_args(argv)
    try:
        result = adopt_repair(args.parent, args.admission, args.out)
    except (RuntimeError, ValueError, TypeError, KeyError, OSError) as error:
        parser.exit(2, f'目标迁移失败：{error}\n')
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
