"""Chaosinger v2 训练入口；模块导入不会解析命令行或启动训练。"""
from __future__ import annotations

import argparse
import json
import multiprocessing
from pathlib import Path
import sys
import traceback
from typing import Sequence

# 支持模块入口与直接执行脚本；Windows spawn 子进程仍不会进入 main。
if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main(argv: Sequence[str] | None = None) -> int:
    """Windows spawn 子进程不会进入此函数，只有主进程处理训练参数。"""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            reconfigure(encoding="utf-8", errors="backslashreplace")
    parser = argparse.ArgumentParser(description="Chaosinger v2 单卡/多卡训练、验证和严格断点恢复")
    parser.add_argument("--config", default=None, help="项目内相对 YAML；已有实验优先读取其 config.yaml")
    parser.add_argument("--exp_name", help="实验名；输出至 checkpoints/<exp_name>，再次启动自动续训")
    parser.add_argument("--hparams", default="", help="临时配置覆盖，如 max_updates=100000,optimizer_args.lr=2e-4")
    parser.add_argument('--loader_workers', type=int,
                        help='固定每 rank 的训练取数进程数；仅影响本次执行，可用于严格续训')
    parser.add_argument('--waveform_samples', type=int, default=None,
                        help='声门辅助录音抽样：0为全量，正整数只对source_only生效；新训省略读YAML waveform_samples，续训省略恢复断点策略')
    parser.add_argument('--deterministic', action=argparse.BooleanOptionalAction, default=None,
                        help='明确选择严格确定性GPU执行；省略则续训复用该运行已登记策略，新训练保留库默认')
    start_mode = parser.add_mutually_exclusive_group()
    start_mode.add_argument("--reset", action="store_true",
                            help="重新训练：持训练锁归档旧运行，从步数0新建模型/EMA/优化器/LR调度/RNG；不能与 --resume 或微调并用")
    start_mode.add_argument("--resume", default=None, help="项目内相对 .pt 或 latest.json 路径；严格恢复全部训练状态")
    parser.add_argument("--dry-run", action="store_true",
                        help="只检查配置、文件存在和 CPU 模型参数，不创建优化器或开始训练")
    arguments = parser.parse_args(argv)
    try:
        # 延迟依赖导入，--help 不需要加载 torch、模型或数据 worker。
        from basics.config import PROJECT_ROOT
        if Path.cwd().resolve() != PROJECT_ROOT:
            raise ValueError("请在项目根目录执行 python -m scripts.train，确保所有路径相对项目")
        from scripts.experiments import training_arguments
        config, resume = training_arguments(arguments.config, arguments.exp_name,
            hparams=arguments.hparams, reset=arguments.reset, resume=arguments.resume)
        if not arguments.dry_run:
            from training.execution_policy import configure
            configure(config, resume=resume, explicit=arguments.deterministic)
        from training.runner import run_training
        result = run_training(config, resume, dry_run=arguments.dry_run, restart=arguments.reset,
                              loader_workers=arguments.loader_workers, waveform_samples=arguments.waveform_samples)
        if arguments.dry_run:
            print(json.dumps(result, ensure_ascii=False, sort_keys=True, allow_nan=False), flush=True)
        return 0
    except KeyboardInterrupt:
        print("训练已被中断；请使用最后成功提交的 checkpoint 恢复，诊断快照不作续训断点。", file=sys.stderr)
        return 130
    except ModuleNotFoundError as error:
        print(f"缺少运行依赖或尚未落盘的模块：{error.name}。请检查项目 env 和模块文件；入口不会自动安装依赖。", file=sys.stderr)
        traceback.print_exc()
        return 1
    except Exception as error:
        print(f"训练入口失败：{type(error).__name__}: {error}", file=sys.stderr, flush=True)
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    multiprocessing.freeze_support()
    raise SystemExit(main())
