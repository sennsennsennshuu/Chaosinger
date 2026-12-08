"""v3 统一公开 API；按需导入，包导入本身不加载模型或执行预处理。"""
from importlib import import_module

_EXPORTS = {
    'extract_features': 'preprocessing.v3_features',
    'alignment_from_events': 'preprocessing.v3_features',
    'V3FeatureCache': 'preprocessing.v3_cache',
    'FrozenFeatureReader': 'preprocessing.v3_cache',
    'prepare_cache': 'preprocessing.v3_cache',
    'prepare_from_base': 'preprocessing.v3_cache',
    'load_manifest': 'preprocessing.v3_cache',
    'load_item': 'preprocessing.v3_cache',
}
__all__ = list(_EXPORTS)


def __getattr__(name):
    """保留明确 v3 API 的按需导入；未知或旧接口直接拒绝。"""
    if name not in _EXPORTS:
        raise AttributeError(f'preprocessing 没有公开接口 {name!r}')
    value = getattr(import_module(_EXPORTS[name]), name)
    globals()[name] = value
    return value
