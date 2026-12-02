"""向现有 ACO TensorBoard run 补原录音；不创建模型，不启动训练或 TensorBoard。"""
from __future__ import annotations

import argparse
import json

from basics.config import PROJECT_ROOT, load_config
from training.gt_audio import publish_ground_truth
from training.tensorboard import TensorBoardMonitor
from utils.checkpoint import contained_path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', required=True, help='既有 ACO 实验相对目录')
    parser.add_argument('--report', help='可选的项目内 JSON 收据相对路径')
    args = parser.parse_args(argv)
    output_dir = contained_path(args.output_dir)
    config = load_config((output_dir / 'config.yaml').relative_to(PROJECT_ROOT).as_posix())
    if config.task != 'acoustic' or contained_path(config.training.output_dir) != output_dir:
        parser.error('output-dir 必须与现有 ACO 配置绑定')
    manifest = contained_path(config.training.prepared_dir) / 'valid.jsonl'
    with manifest.open(encoding='utf-8') as handle:
        records = [json.loads(line) for line in handle if line.strip()]
    # 新事件写进同一实验目录，不发 purge，不更改既有事件或另建预览 run。
    with TensorBoardMonitor(output_dir / 'tensorboard', enabled=config.training.tensorboard) as monitor:
        result = publish_ground_truth(monitor, records, config.training.num_valid_plots)
    if args.report:
        report = contained_path(args.report)
        report.parent.mkdir(parents=True, exist_ok=True)
        report.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(result, ensure_ascii=False), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
