"""复用原生训练器的一次明确目标续接：先全库预检，证据齐全后才训练。

本入口避免先独立扫描全库、随后 scripts.train 再扫一次。数据检查与正式
训练仍分别调用同一 inspect_prepared_data / TrainingRunner.run，不复制训练
方程，不加载研究权重，也不将研究256步写入正式曝光。
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import os
from pathlib import Path
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--parent', required=True)
    parser.add_argument('--parent-sha', required=True)
    parser.add_argument('--admission', required=True)
    parser.add_argument('--state-dir', required=True)
    parser.add_argument('--loader-workers', type=int, default=8)
    parser.add_argument('--max-wait', type=float, default=600.)
    args = parser.parse_args()
    for name in (args.parent, args.admission, args.state_dir):
        path = Path(name)
        if path.is_absolute() or '..' in path.parts:
            raise ValueError('所有开发输入输出均使用项目内相对路径')
    state_dir = Path(args.state_dir)
    state_dir.mkdir(parents=True, exist_ok=False)

    import torch
    from basics.config import config_from_dict
    from training.execution_policy import configure
    from training.flow_velocity_migration import candidate_fields, install_velocity_continuation
    from training.runner import TrainingRunner, inspect_prepared_data
    from utils.checkpoint import _atomic_json as write_json
    from utils.checkpoint import _check_metadata, file_sha256, read_checkpoint, stable_hash

    if file_sha256(Path(args.parent)) != args.parent_sha:
        raise ValueError('正式完整父摘要不符')
    parent = read_checkpoint(args.parent)
    values = deepcopy(parent['config'])
    values['loss'].update(candidate_fields(parent['step']))
    config = config_from_dict(values)
    if not 0 <= args.loader_workers <= config.training.max_workers or not 0 < args.max_wait <= 900.:
        raise ValueError('并发或有界等待参数无效')
    configure(config, resume=args.parent)
    torch.set_num_threads(max(1, config.training.cpu_threads))
    sources = {name: file_sha256(Path(name)) for name in (
        'basics/config.py', 'modules/neural/split.py', 'modules/neural/split_objective.py',
        'modules/neural/flow_start_terminal.py', 'training/runner.py',
        'training/acoustic_cache_execution_identity.py', 'training/flow_velocity_migration.py')}
    state = {'status': 'native_full_data_preflight', 'pid': os.getpid(),
        'parent': args.parent, 'parent_sha256': args.parent_sha, 'formal_updates_added': 0,
        'research_weights_adopted': False, 'started_unix': time.time(), 'source_sha256': sources}
    write_json(state_dir/'state.json', state)
    try:
        # 原生正式完整性检查逐句核特征、掩码、时钟、数组摘要及冻结教师。
        prepared = inspect_prepared_data(config)
        expected = deepcopy(parent['metadata'])
        expected['config'] = config.to_dict()
        expected['config_hash'] = stable_hash(config.to_dict())
        _check_metadata(expected, prepared.metadata)
        state.update(status='native_preflight_passed_waiting_listening_admission',
            native_preflight_seconds=time.time()-state['started_unix'],
            data_fingerprint=prepared.metadata['data']['fingerprint'],
            records={k: len(v) for k, v in prepared.records.items()})
        write_json(state_dir/'state.json', state)
        deadline = time.monotonic()+args.max_wait
        while not Path(args.admission).is_file():
            if time.monotonic() >= deadline:
                raise TimeoutError('独立听评/主线采用记录尚未齐全，未开启正式训练')
            time.sleep(1.)
        if sources != {name: file_sha256(Path(name)) for name in sources}:
            raise RuntimeError('预检后来源变化，不能用旧验收启动新代码')
        migration = install_velocity_continuation(args.admission, state_dir/'migration')
        state.update(status='native_formal_restore_starting', migration=migration)
        write_json(state_dir/'state.json', state)
        # 正式 run 的锁、EMA/Muon/LR/RNG恢复、日志、TB、异步验证及保存均由
        # 原生训练器负责；本入口没有第二套循环或另记研究步数的逻辑。
        runner = TrainingRunner(config, prepared, loader_workers=args.loader_workers)
        result = runner.run(migration['checkpoint'])
        state.update(status='native_formal_runner_returned', result=result)
    except BaseException as error:
        state.update(status='failed_preserved', error={'type': type(error).__name__, 'message': str(error)})
        raise
    finally:
        state['last_updated_unix'] = time.time()
        write_json(state_dir/'state.json', state)


if __name__ == '__main__':
    main()
