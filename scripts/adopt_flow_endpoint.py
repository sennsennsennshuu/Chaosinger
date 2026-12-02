"""显式核验受监控终点续接协议，输出新检查点和回执，正式切换由主线程持锁。"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from training.flow_endpoint_migration import adopt_endpoint


def main(argv: list[str] | None = None) -> int:
    """三个路径均相对项目根，禁止覆盖正式配置或 latest，永不自动启动训练。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--parent', required=True, help='完整正式 39000 步父 .pt，相对路径')
    parser.add_argument('--protocol', required=True, help='显式受监控续接协议 JSON，相对路径')
    parser.add_argument('--protocol-sha256', help='可选的外部固定协议 SHA256')
    parser.add_argument('--out', required=True, help='不存在的新 .pt，同时生成 .receipt.json')
    args = parser.parse_args(argv)
    try:
        result = adopt_endpoint(args.parent, args.protocol, args.out,
                                expected_protocol_sha256=args.protocol_sha256)
    except (RuntimeError, ValueError, TypeError, KeyError, OSError) as error:
        parser.exit(2, f'终点全状态迁移失败：{error}\n')
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
