"""bgy 身份版本迁移入口：探针、构建新数据、迁移指定父完整状态；从不启动训练。"""
from __future__ import annotations
import os
os.environ['CUDA_VISIBLE_DEVICES']='-1'
import argparse
import json
from pathlib import Path
import torch
from basics.config import config_from_dict
from preprocessing.bgy_identity_revision import probe,revise,relative
from training.bgy_identity_migration import migrate_checkpoint,load_expected_parent


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('probe','build','checkpoint'))
    parser.add_argument('--parent')
    parser.add_argument('--expected-parent-sha',help='build/checkpoint必须指定实际输入父SHA256')
    parser.add_argument('--expected-parent-step',type=int,help='build/checkpoint必须指定实际输入父step')
    parser.add_argument('--source',default='data/test_v2')
    parser.add_argument('--target',required=True)
    parser.add_argument('--receipt')
    parser.add_argument('--threads',type=int,default=2)
    args=parser.parse_args()
    torch.set_num_threads(args.threads)
    if args.action!='probe' and (not args.parent or args.expected_parent_sha is None or args.expected_parent_step is None):
        parser.error('build/checkpoint必须指定--parent、--expected-parent-sha和--expected-parent-step')
    if args.action=='probe':result=probe(args.target)
    elif args.action=='checkpoint':
        if not args.parent or not args.receipt:parser.error('checkpoint需要--parent与--receipt')
        result=migrate_checkpoint(args.parent,args.receipt,args.target,
            expected_parent_sha=args.expected_parent_sha,expected_parent_step=args.expected_parent_step)
    else:
        if not args.parent:parser.error('build需要--parent')
        parent=load_expected_parent(args.parent,expected_parent_sha=args.expected_parent_sha,
                                    expected_parent_step=args.expected_parent_step)
        result=revise(config_from_dict(parent['config']),parent,args.source,args.target)
    # 禁止输出metadata.features等全库列表；只给主线程短收据。
    print(json.dumps({k:v for k,v in result.items() if k in ('ficlone','free_bytes','schema','status','source','target','teacher_predictions','unchanged_records','target_cache_sha256','path','sha256','step','training_started')},ensure_ascii=False,indent=2))
    if torch.cuda.is_initialized():raise RuntimeError('CPU入口意外初始化CUDA')


if __name__=='__main__':main()
