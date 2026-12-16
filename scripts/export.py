"""唯一384d v3导出入口（对齐 v2 声库格式）；成品与验收分开写入，随机结构验收必须显式声明。"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys

# 同时支持 python -m scripts.export 与 python scripts/export.py。
if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main(argv=None):
    parser=argparse.ArgumentParser(description='v3 VAR/ACO/Vocoder ONNX导出（对齐 v2 声库格式）与CPU数值验真')
    parser.add_argument('--checkpoint',help='项目相对v3检查点路径；导出单组件')
    parser.add_argument('--variance-checkpoint',help='完整suite的VAR检查点')
    parser.add_argument('--acoustic-checkpoint',help='完整suite的ACO检查点')
    parser.add_argument('--out','--output',dest='output',required=True,help='正式声库用 artifacts/export/ 下的新目录，验收使用 work/ 子目录')
    parser.add_argument('--steps',type=int,help='图内 flow 细化步数，省略时默认 8')
    parser.add_argument('--include-vocoder',action='store_true',
                        help='单组件 Acoustic 导出时同时生成同级 vocoder/ 目录')
    parser.add_argument('--vocoder_out','--vocoder-out',dest='vocoder_out',
                        help='单组件 Acoustic 独立声码器输出目录，须与 --out 同级')
    parser.add_argument('--vocoder-only',action='store_true',help='从ACO检查点导出独立声码器')
    speakers=parser.add_mutually_exclusive_group()
    speakers.add_argument('--export_spk','--export-spk',dest='export_spk',action='append',
                          metavar='[NAME=]SPEAKER_OR_MIX',
                          help='可重复：选择单个声线或 NAME=A:0.5|B:0.5 混合，导出对应 .emb')
    speakers.add_argument('--freeze_spk','--freeze-spk',dest='freeze_spk',
                          help='固定一个声线或显式别名混合，从图中移除 speaker_id 输入')
    parser.add_argument('--emb_name','--emb-name',dest='emb_name',action='append',
                        metavar='[PUBLIC=]NAME',
                        help='可重复：指定 .emb 文件名而不改声线编号；单声线可直接写文件名')
    parser.add_argument('--external-data',action='store_true',help='强制外部权重侧车；正式384d默认单文件内联')
    parser.add_argument('--validation-only',action='store_true',help='允许随机初始化384d检查点，仅作工程验收')
    args=parser.parse_args(argv)
    if args.steps is not None and args.steps < 1:
        parser.error('--steps 必须为正整数')
    if args.include_vocoder and args.vocoder_out is not None:
        parser.error('--include-vocoder 与 --vocoder_out 二选一')
    from deployment.onnx import export_onnx,export_suite,export_vocoder
    options={'external_weights':args.external_data,'validation_only':args.validation_only}
    speaker_options={'export_spk':args.export_spk,'freeze_spk':args.freeze_spk,
                     'emb_names':args.emb_name,'steps':args.steps}
    if args.checkpoint:
        if args.variance_checkpoint or args.acoustic_checkpoint:
            parser.error('单组件checkpoint与suite检查点不能混用')
        if args.vocoder_only:
            if args.include_vocoder or args.vocoder_out is not None or any(v is not None for v in speaker_options.values()):
                parser.error('--vocoder-only 不能与声线/steps/--include-vocoder 混用')
            report=export_vocoder(args.checkpoint,args.output,**options)
        else:
            vocoder_output=args.vocoder_out
            if args.include_vocoder:
                vocoder_output=(Path(args.output).parent/'vocoder').as_posix()
            report=export_onnx(args.checkpoint,args.output,**options,**speaker_options,
                               vocoder_out=vocoder_output)
    else:
        if not args.variance_checkpoint or not args.acoustic_checkpoint or args.vocoder_only or args.include_vocoder or args.vocoder_out is not None:
            parser.error('推荐同时指定--variance-checkpoint与--acoustic-checkpoint导出完整suite')
        report=export_suite(args.variance_checkpoint,args.acoustic_checkpoint,args.output,
                            **options,**speaker_options)
    print(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False))
    return 0


if __name__=='__main__':
    raise SystemExit(main())
