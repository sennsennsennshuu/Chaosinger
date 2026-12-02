"""准备原父 EMA 的独立状态锚；--help 和模块导入不会创建模型或启动 GPU。"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main(argv=None):
    for stream in (sys.stdout, sys.stderr):
        if callable(getattr(stream, 'reconfigure', None)):
            stream.reconfigure(encoding='utf-8', errors='backslashreplace')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True, help='项目相对的原 revision0 父 .pt 或 latest.json')
    parser.add_argument('--out', required=True, help='项目相对的独立 .data；禁止覆盖正式特征/分析/父模型')
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    parser.add_argument('--workers', type=int, default=4, help='原 Dataset 的 spawn worker 数；默认 4')
    parser.add_argument('--replace', action='store_true', help='全量回读验收后原子替换旧锚文件')
    args = parser.parse_args(argv)
    if not 0 <= args.workers <= 32:
        parser.error('--workers 必须为 0..32')
    try:
        from basics.config import PROJECT_ROOT
        if Path.cwd().resolve() != PROJECT_ROOT:
            raise ValueError('请在项目根目录运行 python -m scripts.prepare_variance_anchor')
        from training.variance_state_anchor import prepare_variance_state_anchor

        def progress(split, uid, count):
            if count == 1 or count % 100 == 0:
                print(f'已冻结 {count} 句状态，当前 {split}: {uid}', file=sys.stderr, flush=True)

        result = prepare_variance_state_anchor(args.checkpoint, args.out, device=args.device,
            workers=args.workers, replace=args.replace, progress=progress)
        print(json.dumps(result, ensure_ascii=False, sort_keys=True, allow_nan=False), flush=True)
        return 0
    except KeyboardInterrupt:
        print('状态锚生成已中断；未完成文件不发布，原已提交缓存保留。', file=sys.stderr, flush=True)
        return 130
    except Exception as error:
        print(f'状态锚准备失败：{type(error).__name__}: {error}', file=sys.stderr, flush=True)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
