"""在真实项目环境准备 Acoustic 冻结条件；导入和 --help 均不会运行教师。"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def replacement_waveform_deflate(config, requested, *, replace=False, without_waveform=False):
    """未显式指定时，替换已有共享缓存应沿用其真实无损存储级别。

    旧缓存可能依靠无损压缩才容得下原子替换的双份文件。省略参数不能把它悄悄
    膨胀成未压缩波形。首次准备、独立旧缓存及无波形目标仍保持原默认0；显式0
    也始终有效。这里只读已封口容器的声明，不读取旧教师网络或复制旧预测。
    """
    if requested is not None:
        return requested
    if (not replace or without_waveform or config.loss.waveform <= 0.
            or config.training.acoustic_condition_mode != 'embedded'):
        return 0
    from training.acoustic_cache import cache_path, _read_metadata
    from utils.indexed_datasets import IndexedFeatureReader
    from utils.shared_features import feature_layout

    path = cache_path(config)
    if not path.exists():
        return 0
    _, region = feature_layout(path)
    if region is None:
        return 0
    with IndexedFeatureReader(path, region=region, allow_waveform_deflate=True) as reader:
        # 声明损坏时明确报错，不能退回0并继续占满磁盘。
        _read_metadata(reader)
        return reader.waveform_deflate


def main(argv=None):
    for stream in (sys.stdout, sys.stderr):
        if callable(getattr(stream, 'reconfigure', None)):
            stream.reconfigure(encoding='utf-8', errors='backslashreplace')
    parser = argparse.ArgumentParser(description='将 Acoustic 冻结条件和波形写入共享 features.data（旧配置支持独立缓存）')
    parser.add_argument('--config', default='configs/acoustic.yaml', help='项目内相对 YAML 配置')
    parser.add_argument('--device', default='cpu', help='显式设备 cpu 或 cuda[:index]，默认 cpu')
    parser.add_argument('--variance-checkpoint', help='覆盖冻结教师的项目相对 .pt 或 latest.json 路径')
    parser.add_argument('--without-waveform', action='store_true', help='仅缓存冻结条件；要求 loss.waveform=0')
    parser.add_argument('--replace', action='store_true', help='新缓存完整验收后原子替换旧缓存')
    parser.add_argument('--reflink', action='store_true',
                        help='同盘写时复制共享基础区段；文件系统不支持时立即报错')
    parser.add_argument('--verify-relocated-audio', action='store_true',
                        help='以原教师绑定的分析库逐录音核验复制后的 SHA-256 与采样几何')
    parser.add_argument('--waveform-deflate', type=int, choices=(0, 1, 4), default=None, metavar='{0,1,4}',
                        help='仅压缩 embedded 波形：0 原布局，1 推荐，4 更高压缩；替换时省略则沿用既有级别，首次默认0')
    parser.add_argument('--max-append-bytes', type=int,
                        help='限制实际追加区段及尾标的字节数，不计 reflink 基础区段')
    parser.add_argument('--min-free-bytes', type=int,
                        help='暂存写入和原子替换前必须保留的实盘可用字节数')
    arguments = parser.parse_args(argv)
    try:
        from basics.config import PROJECT_ROOT, config_from_dict, load_config
        if Path.cwd().resolve() != PROJECT_ROOT:
            raise ValueError('请在项目根目录执行 python -m scripts.prepare_training_cache')
        from training.acoustic_cache import prepare_training_cache
        config = load_config(arguments.config)
        if arguments.variance_checkpoint is not None:
            values = config.to_dict()
            values['training']['variance_checkpoint'] = arguments.variance_checkpoint
            # 覆盖也走完整配置校验，拒绝绝对路径、越界路径和错误任务配置。
            config = config_from_dict(values)
        waveform_deflate = replacement_waveform_deflate(config, arguments.waveform_deflate,
            replace=arguments.replace, without_waveform=arguments.without_waveform)
        if arguments.waveform_deflate is None and waveform_deflate:
            print(f'替换缓存沿用既有无损波形压缩级别：{waveform_deflate}', file=sys.stderr, flush=True)
        def progress(split, uid, count):
            if count == 1 or count % 100 == 0:
                print(f'已缓存 {count} 句，当前 {split}: {uid}', file=sys.stderr, flush=True)
        result = prepare_training_cache(config, device=arguments.device,
            waveform=False if arguments.without_waveform else None,
            replace=arguments.replace, progress=progress, reflink=arguments.reflink,
            verify_relocated_audio=arguments.verify_relocated_audio, waveform_deflate=waveform_deflate,
            max_append_bytes=arguments.max_append_bytes, min_free_bytes=arguments.min_free_bytes)
        import json
        print(json.dumps(result, ensure_ascii=False, sort_keys=True, allow_nan=False), flush=True)
        return 0
    except KeyboardInterrupt:
        print('缓存准备已中断；未完成的文件不会作为训练缓存发布。', file=sys.stderr)
        return 130
    except Exception as error:
        print(f'准备训练缓存失败：{type(error).__name__}: {error}', file=sys.stderr, flush=True)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
