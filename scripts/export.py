"""按 checkpoint 任务导出 Acoustic、Variance 或历史统一模型。"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

# 同时支持 python -m scripts.export 与 python scripts/export.py。
if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description='Chaosinger v2：按检查点任务导出一张 ONNX 推理图')
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--exp', help='checkpoints 下实验名或唯一前缀')
    source.add_argument('--checkpoint', help='也可显式指定项目内 v2 checkpoint')
    parser.add_argument('--ckpt', type=int, help='已保留的优化器更新步数；省略时读取 latest.json')
    parser.add_argument('--out', '--output', dest='out', help='项目内输出目录；默认 artifacts/<实验名>')
    parser.add_argument('--steps', type=int, help='图内 flow 细化步数，省略时使用 checkpoint 配置')
    parser.add_argument('--include-vocoder', action='store_true',
                        help='Acoustic同时导出同级vocoder目录；可用--vocoder_out显式指定目录')
    parser.add_argument('--vocoder_out', help='Acoustic独立声码器输出目录，须与--out为同级新目录')
    parser.add_argument('--acoustic-reference', '--acoustic_reference',
                        help='新版颤音VAR显式配对的既有ACO目录；仅绑定图SHA并转换接收坐标，不复制ACO')
    speakers = parser.add_mutually_exclusive_group()
    speakers.add_argument('--export_spk', action='append', metavar='[NAME=]SPEAKER_OR_MIX',
                          help='可重复：选择单个声线或 NAME=A:0.5|B:0.5 混合，导出实际 embedding 与 .emb')
    speakers.add_argument('--freeze_spk', help='固定一个声线或显式别名混合，从图中移除 speaker_id 输入')
    parser.add_argument('--emb_name', action='append', metavar='[PUBLIC=]NAME',
                        help='可重复：指定 embedding 文件名而不改声线编号；单声线可只写 opencpop')
    parser.add_argument('--format', choices=('onnx', 'native'), default='onnx',
                        help='默认 ONNX；native 仅用于历史统一模型')
    args = parser.parse_args(argv)
    from basics.config import PROJECT_ROOT
    if Path.cwd().resolve() != PROJECT_ROOT:
        parser.error('请在 v2 项目根目录执行命令')
    if args.ckpt is not None and (args.ckpt < 0 or args.exp is None):
        parser.error('--ckpt 必须是非负步数，且与 --exp 一起使用')
    if args.steps is not None and args.steps < 1:
        parser.error('--steps 必须为正整数')
    from scripts.experiments import export_checkpoint, experiment_directory
    checkpoint = export_checkpoint(args.exp, args.ckpt) if args.exp else args.checkpoint
    if args.out is None:
        if args.exp is None:
            parser.error('使用 --checkpoint 时必须同时指定 --out')
        experiment = experiment_directory(args.exp, match_prefix=True)
        label = experiment.relative_to(PROJECT_ROOT / 'checkpoints')
        output = (Path('artifacts') / label).as_posix()
    else:
        output = args.out
    if args.format == 'native':
        if args.export_spk is not None or args.freeze_spk is not None or args.steps is not None or args.emb_name is not None or args.vocoder_out is not None or args.acoustic_reference is not None:
            parser.error('声线选择/混合/固定与 steps 仅适用于 ONNX 格式')
        from deployment.native import export_bundle
        result = export_bundle(checkpoint, output, args.include_vocoder)
    else:
        from deployment.onnx import export_onnx
        if args.include_vocoder and args.vocoder_out is not None:
            parser.error('--include-vocoder与--vocoder_out二选一')
        vocoder_output = args.vocoder_out
        if args.include_vocoder:
            # 公共CLI采用独立组件布局；底层库保留旧内联接口供历史断点验证。
            vocoder_output = (Path(output).parent / 'vocoder').as_posix()
        paired = {} if args.acoustic_reference is None else {'acoustic_reference': args.acoustic_reference}
        result = export_onnx(checkpoint, output, steps=args.steps,
            export_spk=args.export_spk, freeze_spk=args.freeze_spk,
            include_vocoder=False, expected_step=args.ckpt, emb_names=args.emb_name,
            vocoder_out=vocoder_output, **paired)
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    return 0


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print('导出已中断，未完成产物不能作为正式声库。', file=sys.stderr)
        raise SystemExit(130)
    except (ValueError, FileNotFoundError, FileExistsError, ImportError, NotImplementedError) as error:
        print(f'导出失败：{error}', file=sys.stderr)
        raise SystemExit(1)
