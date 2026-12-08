"""v3 分析与二值化共用双根注册入口；F0 必须由 RMVPE 提供。"""
from preprocessing.v3_contract import V3Analyzer, load_observation_contract
from preprocessing.v3_features import extract_features, alignment_from_events
from preprocessing.v3_cache import V3FeatureCache, FrozenFeatureReader, prepare_cache, load_manifest, load_item
from preprocessing.pipeline import prepare_registered, scan_registry, main

prepare = prepare_registered
__all__ = ['V3Analyzer', 'load_observation_contract', 'extract_features', 'alignment_from_events',
    'V3FeatureCache', 'FrozenFeatureReader', 'prepare', 'prepare_registered', 'prepare_cache',
    'scan_registry', 'load_manifest', 'load_item']

if __name__ == '__main__':
    main()
