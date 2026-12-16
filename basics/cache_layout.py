"""双阶段共用数据文件的索引解析，不改变自动标注器的配置合同。"""
from pathlib import Path


def cache_manifest_path(directory: str | Path, stage: str) -> Path:
    """按阶段选择特征索引，返回与传入目录相同形式的相对或绝对 Path。

    正式目录优先使用阶段索引，若两份索引都没有，允许读取旧的阶段子目录。
    工作区和历史缓存以任一阶段索引为平铺标记。只生成了一阶段时，
    另一阶段应报告对应索引缺失，不能悄悄读取残留的 manifest.json。
    """
    from basics.config import PROJECT_ROOT, prepared_cache_path
    if stage not in ('pretrain', 'finetune'):
        raise ValueError('缓存阶段仅支持 pretrain/finetune')
    if not isinstance(directory, (str, Path)) or not str(directory).strip():
        raise ValueError('缓存目录必须为非空路径')
    folder = Path(str(directory).replace('\\', '/'))
    # 写入器会传入已校验的绝对目录。先按字面路径收回项目内，再逐级校验；
    # 不能提前 resolve 消掉 .. 或链接，也不能用进程当前目录判断文件是否存在。
    relative = folder.relative_to(PROJECT_ROOT) if folder.is_absolute() else folder
    root = prepared_cache_path(relative, allow_base=True)
    flat = root == PROJECT_ROOT / 'data' / 'binary' or any(
        (root / f'index_{name}.json').is_file() for name in ('pretrain', 'finetune'))
    # 只在两个新索引均不存在时兼容本地旧预处理器。缺单个索引不能串用历史缓存。
    if (root == PROJECT_ROOT / 'data' / 'binary'
            and not any((root / f'index_{key}.json').exists() for key in ('pretrain', 'finetune'))
            and (root / stage / 'manifest.json').is_file()):
        folder = folder / stage
        root = prepared_cache_path(relative / stage)
        flat = False
    filename = f'index_{stage}.json' if flat else 'manifest.json'
    selected = root / filename
    if selected.is_symlink() or selected.is_junction():
        raise ValueError('缓存索引不能是符号链接或 junction')
    return folder / filename
