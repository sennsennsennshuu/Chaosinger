"""显式选择学习阶段与任务：先验收最终VAR，ACO两段绑定同一教师。"""
import argparse
from scripts.train import main as train_main

def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task',required=True,choices=('variance','acoustic'))
    parser.add_argument('--stage',required=True,choices=('pretrain','finetune'))
    parser.add_argument('--overlay',action='append',default=[])
    parser.add_argument('--manifest')
    parser.add_argument('--resume')
    parser.add_argument('--init-checkpoint')
    parser.add_argument('--init-weights',choices=('model','ema'))
    parser.add_argument('--target-speaker',action='append',default=[])
    parser.add_argument('--variance-checkpoint')
    parser.add_argument('--dry-run',action='store_true')
    args=parser.parse_args(argv)
    if args.task=='acoustic' and not args.variance_checkpoint:
        parser.error('ACO任务必须显式绑定已经验收的最终VAR权重（两个阶段共用）')
    if args.resume and args.init_checkpoint:
        parser.error('resume和init-checkpoint分别属于续训和跨阶段，不能同时指定')
    command=['--config','configs/'+args.task+'.yaml','--stage',args.stage]
    for overlay in args.overlay:command+=['--overlay',overlay]
    for key in ('manifest','resume','init_checkpoint','init_weights','variance_checkpoint'):
        value=getattr(args,key)
        if value:command+=['--'+key.replace('_','-'),value]
    for speaker in args.target_speaker:command+=['--target-speaker',speaker]
    if args.dry_run:command+=['--dry-run']
    return train_main(command)

if __name__=='__main__':raise SystemExit(main())

