"""在原run延长完整VAR日程，或把同源扩训合回原run；随后普通续训。"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--resume', help='项目内完整PT或latest.json相对路径；默认原目录延长')
    mode.add_argument('--merge-from', help='合回原run的同源扩训实验名；须先停止两处训练')
    parser.add_argument('--exp-name', help='合并的原实验名；普通扩训省略则沿用原run')
    parser.add_argument('--max-steps', type=int, help='真实累计总更新数，例如80000')
    args = parser.parse_args(argv)
    from basics.config import PROJECT_ROOT
    if Path.cwd().resolve() != PROJECT_ROOT:
        raise ValueError('请在项目根目录执行')
    import torch
    torch.set_num_threads(2)
    from training.training_extension import extend_training, merge_extended_training
    if args.merge_from:
        if not args.exp_name or args.max_steps is not None:
            parser.error('合并需要--exp-name原实验名，且不修改--max-steps')
        result = merge_extended_training(args.merge_from, args.exp_name)
    else:
        if args.max_steps is None:
            parser.error('延长日程需要--max-steps')
        result = extend_training(args.resume, args.exp_name, args.max_steps)
    print(json.dumps(result, ensure_ascii=False), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
