"""显式数据准备入口；--list-datasets 只列配置，不打开任何音频。"""
from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description='读取已对齐CSV，显式准备 v2 特征；不会自动训练')
    parser.add_argument('--config', default='configs/base.yaml')
    parser.add_argument('--hparams', default='', help='临时配置覆盖，格式 key=value,key=value')
    parser.add_argument('--datasets', default=None, help='数据源配置文件；省略时读取主配置 dataset_config')
    parser.add_argument('--dataset', action='append', help='只准备指定入口；可重复，省略则选择所有入口')
    parser.add_argument('--output', help='项目内相对输出目录；默认 training.prepared_dir')
    parser.add_argument('--num_workers', type=int, choices=range(1, 33), default=1,
                        help='并发准备基础特征或分析录音的工作线程数；基础 RMVPE 单实例，默认 1')
    analysis_mode = parser.add_mutually_exclusive_group()
    analysis_mode.add_argument('--append-analysis', action='store_true',
                               help='对已发布二值化追加周期性、声学和构音观察，统一写入可续跑的 analysis.data')
    analysis_mode.add_argument('--check-analysis', action='store_true',
                               help='只读核对分析封口、基础摘要、录音身份、图版本及逐句载荷；不重新提取')
    parser.add_argument('--migrate-supervision', action='store_true',
                        help='升级完整旧缓存，移除声乐监督字段并按数据配置归并 STD 歌手')
    parser.add_argument('--migration-source', help='只读旧准备快照路径；搭配 --migrate-supervision 和独立 --output')
    parser.add_argument('--migration-npz-inventory', help='按原回执校验旧 NPZ 全部文件和数组摘要')
    parser.add_argument('--migrate-storage', action='store_true',
                        help='只把已准备的NPZ无损迁为一个HDF5 .data，不重新提取音频/Mel/RMVPE')
    parser.add_argument('--resume-storage', action='store_true',
                        help='续接已完整写入但因Windows目录占用失败的.data发布，不重做迁移')
    parser.add_argument('--cpu_threads', type=int, choices=range(1, 129), default=None,
                        help='显式指定PyTorch每个算子的CPU线程数；省略则保留环境默认值')
    parser.add_argument('--list-datasets', action='store_true', help='只列配置入口，不处理语料')
    args = parser.parse_args(argv)
    from basics.config import PROJECT_ROOT, load_config
    if Path.cwd().resolve() != PROJECT_ROOT:
        parser.error('请在项目根目录执行本命令')
    config = load_config(args.config)
    from scripts.experiments import override_config
    config = override_config(config, args.hparams)
    # 仅补齐未显式指定的 CLI 参数；主配置的数据源指针成为默认选择。
    if args.datasets is None:
        args.datasets = config.dataset_config
    if (args.migration_source or args.migration_npz_inventory) and not args.migrate_supervision:
        parser.error('迁移来源和 NPZ 回执仅供 --migrate-supervision 使用')
    if args.append_analysis or args.check_analysis:
        if (args.list_datasets or args.dataset or args.migrate_supervision or args.migrate_storage
                or args.resume_storage or args.datasets != config.dataset_config):
            parser.error('追加或核验分析只接受已发布的完整二值化工程')
        output = args.output or config.training.prepared_dir
        if args.check_analysis:
            from scripts.analysis_status import check_analysis
            result = check_analysis(config, output)
        else:
            from preprocessing.prepare_analysis import prepare_analysis
            result = prepare_analysis(config, output, num_workers=args.num_workers, cpu_threads=args.cpu_threads or 1)
        print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
        return 0
    if args.migrate_supervision:
        if (args.list_datasets or args.dataset or args.migrate_storage or args.resume_storage
                or args.datasets != config.dataset_config):
            parser.error('--migrate-supervision 只按主配置升级完整准备工程')
        if args.migration_source and not args.output:
            parser.error('--migration-source 需要独立 --output')
        from preprocessing.migrate_supervision import migrate_supervision
        result = migrate_supervision(config, output_dir=args.output, source_dir=args.migration_source,
                                     npz_inventory=args.migration_npz_inventory)
        print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
        return 0
    if args.migrate_storage or args.resume_storage:
        if args.list_datasets or args.dataset or args.migrate_storage and args.resume_storage:
            parser.error('--migrate-storage 只迁移完整既有工程，不能与来源筛选或只列配置混用')
        from preprocessing.migrate_indexed import migrate_prepared, resume_prepared_publication
        output = args.output or config.training.prepared_dir
        # 本项目既有全库验收文件存在时，将其原 NPZ SHA 作为额外的历史绑定。
        inventory = Path('artifacts/preparation_recovery/feature_inventory.json.gz')
        previous = inventory.as_posix() if output == 'data/prepared' and inventory.is_file() else None
        if args.resume_storage:
            result = resume_prepared_publication(config, output_dir=output)
        else:
            result = migrate_prepared(config, output_dir=output, num_workers=args.num_workers,
                                      previous_inventory=previous)
        print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
        return 0
    from preprocessing.pipeline import _load_sources, prepare
    if args.list_datasets:
        sources = _load_sources(args.datasets, args.dataset)
        print(json.dumps({'processing_started': False, 'entries': [
            {'name': source['name'], 'raw_data_dir': source.get('_configuration', {}).get('raw_data_dir', source['root']),
             'speaker': source['speaker'], 'language': source['language'],
             **{field: source[field] for field in ('include_regex', 'exclude_regex') if field in source},
             'test_prefixes': source['test_prefixes']}
            for source in sources]}, ensure_ascii=False, indent=2))
        return 0
    # 多个读取/压缩 worker 与算子内部并行分开控制，避免层层展开造成过度竞争。
    # --list-datasets 不导入 torch 或改变线程设置；默认CPU执行方式也保持原样。
    if args.cpu_threads is not None:
        import torch
        torch.set_num_threads(args.cpu_threads)
    # 工作线程数只影响执行调度，不写入模型配置、特征键或训练计数。
    # 默认调用形式保持兼容；显式并行时仍由主线程按原顺序提交清单。
    if args.num_workers == 1:
        result = prepare(config, args.datasets, args.output or config.training.prepared_dir, args.dataset)
    else:
        result = prepare(config, args.datasets, args.output or config.training.prepared_dir,
                         args.dataset, num_workers=args.num_workers)
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    return 0


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print('数据准备已中断；旧的已确认版本保留，诊断请查看输出目录旁的失败报告。', file=sys.stderr)
        raise SystemExit(130)
