"""生成乐句：python -m scripts.infer --checkpoint ... --score ... --output ...。"""
from __future__ import annotations
import argparse
import json


def main() -> None:
    parser = argparse.ArgumentParser(description='用已训练 v2 模型、乐谱和原生声乐参数生成音频')
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--checkpoint', help='历史统一模型的相对 checkpoint 路径')
    source.add_argument('--acoustic', help='公开 Acoustic ONNX 声库目录；还需指定 --variance')
    parser.add_argument('--variance', help='配对的公开 Variance ONNX 声库目录')
    parser.add_argument('--vocoder', help='可选的独立声码器目录；省略时按ACO清单读取同级vocoder')
    parser.add_argument('--score', required=True, help='schema_version=2 的 JSON 乐谱')
    parser.add_argument('--output', required=True, help='项目内 .wav 相对路径')
    parser.add_argument('--device', choices=('auto', 'cpu', 'cuda'), default='auto')
    parser.add_argument('--steps', type=int)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--overwrite', action='store_true')
    args = parser.parse_args()
    if args.steps is not None and args.steps < 1:
        parser.error('--steps 必须为正整数')
    if args.acoustic is not None:
        if args.variance is None or args.device == 'cuda' or args.steps is not None:
            parser.error('ONNX合成要求 --acoustic 和 --variance，独立声码器按清单加载；使用ORT CPU，积分步数由导出图决定')
        from inference.split_onnx import SplitOnnxSinger
        with SplitOnnxSinger(args.variance, args.acoustic, args.vocoder) as singer:
            report = singer.synthesize_file(args.score, args.output, seed=args.seed, overwrite=args.overwrite)
    else:
        if args.variance is not None or args.vocoder is not None:
            parser.error('--variance/--vocoder 只能与 --acoustic 并用')
        from inference.native import Singer
        report = Singer(args.checkpoint, args.device).synthesize_file(args.score, args.output,
            seed=args.seed, steps=args.steps, overwrite=args.overwrite)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
