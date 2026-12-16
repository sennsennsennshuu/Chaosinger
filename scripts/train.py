"""v3正式训练入口；门禁不齐或旧权重/缓存一律拒绝。"""
from __future__ import annotations
import argparse,json,multiprocessing
from pathlib import Path
from basics.cache_layout import cache_manifest_path
from basics.config import PROJECT_ROOT, load_config
from training.runner import run_training
from training.transfer import configure_stage, stage_window

def main(argv=None):
    parser=argparse.ArgumentParser(description='Chaosinger v3唯一384d正式训练')
    parser.add_argument('--config',required=True,choices=('configs/variance.yaml','configs/acoustic.yaml'))
    parser.add_argument('--overlay',action='append',default=[])
    parser.add_argument('--stage',choices=('pretrain','finetune'),help='数据/学习阶段，独立于VAR和ACO任务')
    parser.add_argument('--manifest',help='显式指定已封口的项目相对索引，默认按阶段读取 data/binary/index_{stage}.json')
    parser.add_argument('--resume',help='v3完整检查点或latest.json；严格恢复')
    parser.add_argument('--init-checkpoint',help='精调首次启动的v3预训练父检查点，与resume互斥')
    parser.add_argument('--init-weights',choices=('model','ema'),default=None,help='正式训练延续模型与优化器，同时保留独立 EMA；不支持以 EMA 重启')
    parser.add_argument('--target-speaker',action='append',default=None,help='精调仅曝光指定完整歌手名，可重复')
    parser.add_argument('--variance-checkpoint',help='ACO使用的已验收v3 VAR检查点，相对项目根')
    parser.add_argument('--dry-run',action='store_true',help='检查阶段、冻结数据和模型结构，不加载权重或更新参数')
    args=parser.parse_args(argv)
    if Path.cwd().resolve()!=PROJECT_ROOT:raise ValueError('请从v3项目根目录执行')
    if args.resume and args.init_checkpoint:
        parser.error('同阶段resume和跨阶段init-checkpoint不能同时指定')
    if args.dry_run and args.resume:
        parser.error('dry-run不加载检查点；请分开执行结构检查与严格resume')
    config=load_config(args.config,overlays=args.overlay)
    configure_stage(config,args.stage or config.training.dataset_stage,init_checkpoint=args.init_checkpoint,
                    use_ema=config.training.init_use_ema if args.init_weights is None else args.init_weights=='ema',
                    target_speakers=args.target_speaker)
    if args.variance_checkpoint:
        if config.task!='acoustic':raise ValueError('只有ACO任务可指定VAR教师')
        config.training.variance_checkpoint=args.variance_checkpoint
    if args.dry_run:
        import torch
        from training.runner import _build
        from training.v3_data import V3Dataset
        # 与正式训练使用相同的阶段索引，兼容显式指定的旧工作区清单。
        manifest = args.manifest
        if manifest is None:
            manifest = cache_manifest_path(config.training.prepared_dir, config.training.dataset_stage).as_posix()
        dataset=V3Dataset(manifest,split='train',stage=config.training.dataset_stage,
                          target_speakers=config.training.target_speakers)
        with torch.device('meta'):model=_build(config,dataset.tables)
        window = stage_window(config.training)
        result={'schema_version':3,'task':config.task,'dataset_stage':config.training.dataset_stage,
                'stage_start':window.stage_start,'stage_end':window.stage_end,
                'stage_updates':window.stage_updates,'train_samples':len(dataset),'learning_rate':config.training.learning_rate,
                'warmup_steps':config.training.warmup_steps,'output_dir':config.training.output_dir,
                'parameters':sum(p.numel() for p in model.parameters()),'weights_loaded':False,'optimizer_updates':0}
    else:
        # 省略字段可从已验签断点恢复，显式字段必须逐值匹配；False/空列表也不能丢。
        explicit=set()
        for name,value in (('dataset_stage',args.stage),('init_checkpoint',args.init_checkpoint),
                           ('init_use_ema',args.init_weights),('target_speakers',args.target_speaker)):
            if value is not None:explicit.add(name)
        result=run_training(config,args.resume,manifest=args.manifest,resume_explicit_fields=explicit)
    print(json.dumps(result,ensure_ascii=False),flush=True)
    return 0

if __name__=='__main__':
    multiprocessing.freeze_support()
    raise SystemExit(main())

