"""完整v3乐谱推理入口；schema3词典/音符/元音起拍不被张量占位API替代。"""
from __future__ import annotations
import argparse
import json


def main(argv=None):
    parser=argparse.ArgumentParser(description='v3完整乐谱、词典与物理状态编辑推理')
    parser.add_argument('--suite','--voicebank',dest='suite',help='声库根目录（含 var/、aco/、vocoder/ 或 suite.json）')
    parser.add_argument('--variance',help='VAR ONNX目录')
    parser.add_argument('--acoustic',help='ACO ONNX目录')
    parser.add_argument('--vocoder',help='Vocoder ONNX目录')
    parser.add_argument('--variance-checkpoint',help='原生VAR检查点，与ACO一起使用')
    parser.add_argument('--acoustic-checkpoint',help='原生ACO检查点')
    parser.add_argument('--score',required=True,help='schema_version=3的JSON乐谱')
    parser.add_argument('--output',required=True,help='artifacts内.wav相对路径')
    parser.add_argument('--device',choices=('cpu','cuda'),default='cpu')
    parser.add_argument('--seed',type=int,default=0)
    parser.add_argument('--detail', action='store_true', help='ACO 细节试听：轻调音高基线、突出字头和谱峰、柔化已减弱的句尾，保留原颤音')
    parser.add_argument('--overwrite',action='store_true')
    args=parser.parse_args(argv)
    if args.variance_checkpoint or args.acoustic_checkpoint:
        if not args.variance_checkpoint or not args.acoustic_checkpoint or any((args.suite,args.variance,args.acoustic,args.vocoder)):
            parser.error('原生推理需要两份独立v3检查点，不能混用ONNX目录')
        from inference.native import Singer
        singer=Singer(args.variance_checkpoint,args.acoustic_checkpoint,device=args.device)
        report=singer.synthesize_file(args.score,args.output,seed=args.seed,overwrite=args.overwrite,detail=args.detail)
    else:
        from inference.split_onnx import SplitOnnxSinger
        with SplitOnnxSinger(args.variance,args.acoustic,args.vocoder,suite=args.suite,provider=args.device) as singer:
            report=singer.synthesize_file(args.score,args.output,seed=args.seed,overwrite=args.overwrite,detail=args.detail)
    print(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False))
    return 0


if __name__=='__main__':
    raise SystemExit(main())
