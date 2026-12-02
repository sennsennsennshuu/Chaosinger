"""实验接口；保留 v2 配置与 checkpoint 的严格检查。

实验名只决定 checkpoints 下的目录，不改变模型、训练目标或数据划分。
临时覆盖使用 YAML 安全解析，不对配置文本执行 eval。
"""
from __future__ import annotations

from pathlib import Path, PureWindowsPath
from typing import Any
import json
import os
import re
import uuid

import yaml

from basics.config import (Config, PROJECT_ROOT, OPTIMIZER_FIELD_MAP,
                           TOP_LEVEL_FIELD_MAP, config_from_dict, load_config,
                           project_path, _UniqueKeyLoader, _validate_tree)


def relative(path: Path) -> str:
    """对外只返回项目相对路径，避免配置绑定当前机器的盘符。"""
    return path.relative_to(PROJECT_ROOT).as_posix()


def experiment_directory(name: str, *, match_prefix: bool = False) -> Path:
    """支持普通/分组实验名；拒绝越界、链接逃逸及歧义前缀。

    导出时要求实验名前缀唯一，防止
    目录枚举顺序让另一份声库被误导出。
    """
    if not isinstance(name, str) or not name.strip() or name != name.strip():
        raise ValueError('exp_name/exp 必须是非空实验名')
    windows = PureWindowsPath(name)
    parts = name.replace('\\', '/').split('/')
    if (windows.drive or windows.root or any(part in ('', '.', '..') for part in parts)
            or any(re.search(r'[<>:"|?*\x00-\x1f]', part) or part.endswith(('.', ' '))
                   or re.fullmatch(r'(?i:CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9])', part.split('.')[0])
                   for part in parts)):
        raise ValueError('实验名不能包含绝对路径、上级路径或非法文件名字符')
    root = project_path('checkpoints', output=True)
    if root != PROJECT_ROOT / 'checkpoints':
        raise ValueError('checkpoints 目录不能重定向到其它位置')
    target = project_path(Path('checkpoints').joinpath(*parts), output=True)
    lexical = PROJECT_ROOT / 'checkpoints' / Path(*parts)
    if target != lexical or not target.is_relative_to(root) or target == root:
        raise ValueError('实验目录不能离开 checkpoints')
    if target.exists():
        if not target.is_dir():
            raise ValueError('实验路径已经存在且不是目录')
        return target
    if match_prefix:
        parent = target.parent
        candidates = [] if not parent.is_dir() else sorted(
            item for item in parent.iterdir()
            if item.name.startswith(parts[-1]) and item.is_dir() and not item.is_symlink())
        if len(candidates) != 1:
            raise ValueError(f'实验前缀必须唯一匹配，当前匹配 {len(candidates)} 项：{name}')
        target = candidates[0].resolve()
        if not target.is_relative_to(root):
            raise ValueError('实验前缀匹配到了项目外链接')
    return target


def _split_overrides(text: str) -> list[str]:
    """逗号仅在引号与括号外分隔，支持列表/字典而不误拆字符串。"""
    if not text.strip():
        return []
    pieces, stack, quote = [], [], None
    start, escaped = 0, False
    for index, char in enumerate(text):
        if quote:
            if escaped:
                escaped = False
            elif char == '\\' and quote == '"':
                escaped = True
            elif char == quote:
                quote = None
        elif char in ('"', "'"):
            quote = char
        elif char in '[{(':
            stack.append(char)
        elif char in ']})':
            if not stack or stack.pop() != {']': '[', '}': '{', ')': '('}[char]:
                raise ValueError('--hparams 的括号不匹配')
        elif char == ',' and not stack:
            pieces.append(text[start:index])
            start = index + 1
    if quote or stack:
        raise ValueError('--hparams 的引号或括号没有闭合')
    pieces.append(text[start:])
    return pieces


def override_config(config: Config, text: str) -> Config:
    """仅覆盖显式叶子，复用配置映射与类型白名单，拒绝重复别名。

    optimizer_args.muon_args.weight_decay 与 training.muon_args.weight_decay
    规范化到同一位置。局部映射也展开为叶子，不能替换整个参数字典，
    否则未显式写出的 momentum/ns_steps 等自定义设置会被静默抹掉。
    """
    values = config.to_dict()
    assigned: set[tuple[str, ...]] = set()
    # 只有这些由配置层声明的优化器选项块允许新增尚未显式设置的叶子。
    # 如 AdamW betas/eps 不一定存在于实例默认字典，但其合法性仍由
    # config_from_dict 的同一份白名单与类型/数值范围校验最终裁决。
    option_blocks = {OPTIMIZER_FIELD_MAP[name] for name in ('muon_args', 'adamw_args')}
    missing = object()

    def apply(target: tuple[str, ...], item: Any, key: str) -> None:
        # 先查已分配的祖先，避免此前误写整个参数块为标量后，子项覆盖
        # 只报“未知字段”而掩盖同一次命令里的互相冲突。
        if any(target[:len(previous)] == previous for previous in assigned):
            raise ValueError(f'--hparams 重复覆盖同一字段或其子项：{key}')
        container = values
        for field in target[:-1]:
            if field not in container or not isinstance(container[field], dict):
                raise ValueError(f'未知配置字段：{key}')
            container = container[field]
        final = target[-1]
        if final not in container and target[:-1] not in option_blocks:
            raise ValueError(f'未知配置字段：{key}')
        current = container.get(final, missing)
        if isinstance(item, dict) and isinstance(current, dict):
            if item:
                for field, child in item.items():
                    apply((*target, field), child, f'{key}.{field}')
                return
            # 已知空映射不清空现有设置；仍记录此次显式声明，重复别名报错。
        if any(previous[:len(target)] == target for previous in assigned):
            raise ValueError(f'--hparams 重复覆盖同一字段或其父项：{key}')
        assigned.add(target)
        if isinstance(item, dict) and isinstance(current, dict):
            return
        # PyYAML 把部分无小数点科学计数法当成字符串。只补数值标量，
        # 不把普通字符串/布尔值/列表元素强制转换成合法的优化器参数。
        if ((type(current) in (int, float) or (current is missing and target[:-1] in option_blocks))
                and isinstance(item, str)
                and re.fullmatch(r'[+-]?(?:\d+(?:\.\d*)?|\.\d+)[eE][+-]?\d+', item)):
            item = float(item)
        container[final] = item

    for piece in _split_overrides(text):
        if not piece.strip():
            continue
        key, separator, encoded = piece.partition('=')
        key = key.strip()
        if not separator or not key or not encoded.strip():
            raise ValueError('--hparams 格式应为 key=value,key=value')
        target = TOP_LEVEL_FIELD_MAP.get(key)
        if key.startswith('optimizer_args.'):
            optimizer_key, *children = key.removeprefix('optimizer_args.').split('.')
            target = OPTIMIZER_FIELD_MAP.get(optimizer_key)
            if target is None:
                raise ValueError(f'未知优化器参数：{key}')
            target = (*target, *children)
        target = target or tuple(key.split('.'))
        # 与 YAML 配置使用同一安全 loader；普通 safe_load 会悄悄覆盖
        # 映射内部重复键，不能用于严格 hparams。展开前也检查循环锚点。
        parsed = yaml.load(encoded.strip(), Loader=_UniqueKeyLoader)
        _validate_tree(parsed)
        apply(target, parsed, key)
    return config_from_dict(values)


def training_arguments(config_path: str | None, exp_name: str | None, *,
                       hparams: str = '', reset: bool = False,
                       resume: str | None = None) -> tuple[Config, str | None]:
    """普通启动优先快照并自动续训；--reset 明确请求同目录从零重训。

    此函数只读配置、不移动旧文件。旧运行的归档必须由训练器持有
    .training.lock 后使用 training.restart.RestartTransaction 执行。
    """
    from training.restart import validate_start_modes
    validate_start_modes(restart=reset, resume=resume)
    directory = experiment_directory(exp_name) if exp_name is not None else None
    snapshot = directory / 'config.yaml' if directory is not None else None
    if reset and config_path is None and snapshot is not None and snapshot.is_file():
        # 没有新 --config 时沿用该实验的超参数，但绝不加载其模型或状态。
        config = load_config(relative(snapshot))
    elif snapshot is not None and snapshot.is_file() and not reset:
        config = load_config(relative(snapshot))
    elif config_path is None and resume is not None and not reset:
        from utils.checkpoint import read_checkpoint
        config = config_from_dict(read_checkpoint(resume)['config'])
    elif directory is not None and config_path is None:
        # 仅留锁文件的失败实验不能按历史统一模型的默认配置启动。
        raise ValueError('该实验没有配置快照；首次训练请显式指定 --config')
    else:
        config = load_config(config_path or 'configs/base.yaml')
    config = override_config(config, hparams)
    if directory is not None:
        values = config.to_dict()
        values['training']['output_dir'] = relative(directory)
        config = config_from_dict(values)
        latest = directory / 'latest.json'
        if not reset and resume is None:
            if latest.is_file():
                resume = relative(latest)
            elif config_path is None:
                raise ValueError('该实验没有已提交的检查点；首次训练请显式指定 --config')
    # 配置层由主线程扩展；兼容字段落在顶层或独立 transfer 节内的情况，
    # 避免重训时意外执行微调初始化，使“从零”实际又载入父权重。
    transfer = getattr(config, 'transfer', config.training)
    validate_start_modes(restart=reset, resume=resume,
                         finetune_enabled=getattr(transfer, 'finetune_enabled', False))
    return config, resume


def save_experiment_config(config: Config) -> None:
    """必须在训练器持有输出目录锁、恢复预检通过后调用。

    dry-run 不调用，不在数据检查失败时发布实验；同目录临时文件完整
    回读后原子替换，不覆盖已有但不相容的实验快照。
    """
    path = project_path(config.training.output_dir, output=True) / 'config.yaml'
    if path.exists():
        if load_config(relative(path)).to_dict() != config.to_dict():
            raise ValueError('实验 config.yaml 与本次生效配置不一致；请使用新 exp_name')
        return
    temporary = path.with_name(f'.config.{uuid.uuid4().hex}.yaml')
    try:
        with temporary.open('x', encoding='utf-8', newline='\n') as handle:
            yaml.safe_dump(config.to_dict(), handle, allow_unicode=True, sort_keys=False)
            handle.flush()
            os.fsync(handle.fileno())
        if load_config(relative(temporary)).to_dict() != config.to_dict():
            raise ValueError('实验配置回读不一致，拒绝发布')
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def export_checkpoint(exp: str, step: int | None = None) -> str:
    """按实验名/唯一前缀与步数选择 v2 checkpoint，不猜测其它格式。"""
    directory = experiment_directory(exp, match_prefix=True)
    latest = directory / 'latest.json'
    pattern = re.compile(r'^step_(\d{9,})_[0-9a-f]{32}\.pt$')
    if step is None:
        if not latest.is_file():
            raise FileNotFoundError(f'实验缺少已提交断点：{relative(latest)}')
        return relative(latest)
    if type(step) is not int or step < 0:
        raise ValueError('--ckpt 必须为非负整数更新步数')
    if latest.is_file():
        index = json.loads(latest.read_text(encoding='utf-8'))
        if index.get('step') == step:
            name = index.get('checkpoint', '')
            match = pattern.fullmatch(name) if isinstance(name, str) else None
            if match is None or int(match[1]) != step:
                raise ValueError('latest.json 的步数与 checkpoint 文件名不一致')
            # 必须固定到不可变 UUID 文件；继续传 latest 会在并行训练提交
            # 后导出另一个步数。若选中权重随后被正常清理，明确失败而不换步。
            selected = directory / name
            if not selected.is_file() or selected.is_symlink():
                raise FileNotFoundError('指定步数的 checkpoint 已不存在')
            from utils.checkpoint import file_sha256
            if file_sha256(selected) != index.get('sha256'):
                raise ValueError('指定 checkpoint 与 latest.json 的 SHA256 不一致')
            return relative(selected)
    matches = [path for path in directory.iterdir()
               if (match := pattern.fullmatch(path.name)) and int(match[1]) == step
               and path.is_file() and not path.is_symlink()]
    if len(matches) != 1:
        raise ValueError(f'第 {step} 步需要唯一保留断点，当前匹配 {len(matches)} 项')
    return relative(matches[0])
