"""v3 双轨只读注册与严格阶段筛选；目录只提供数据集名称，不提供个人身份。

正式根为 full_label/no_label。旧 CSV 的显式身份、语言分区和歌曲规则仍通过
metadata_template 或条目字段复用；没有声明的来源只进入待注册报告，不能训练。
测试/原音频门禁可显式使用 artifacts 下的 test_only 配置，不污染正式两根。
"""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from collections.abc import Mapping
import hashlib
import json

from basics.phonemes import normalize_phoneme_policy
from preprocessing.dataset_config import _DatasetLoader, _plain_tree, _normalize, effective_auto_labeling
from preprocessing.v3_contract import PROJECT_ROOT, input_path, canonical_json, sha256_file

STAGES = ('pretrain', 'finetune')
LABEL_MODES = ('full_label', 'auto_vocal2midi2')
LABEL_MODE_ALIASES = {'no_label': 'auto_vocal2midi2'}
QUALITY_TIERS = ('high', 'standard', 'low')
DEFAULT_ROOTS = {'full_label': 'data/full_label', 'auto_vocal2midi2': 'data/no_label'}
# 默认轨道必须参与注册报告和哈希；精调即使使用 test_only 夹具也只能读取完整标签。
DEFAULT_STAGE_LABEL_MODES = {
    'pretrain': ['full_label', 'auto_vocal2midi2'],
    'finetune': ['full_label'],
}
IDENTITY_FIELDS = frozenset(('dataset_name', 'label_mode', 'quality_tier', 'stages'))


class EmptyStageError(ValueError):
    """空阶段保留完整扫描报告，CLI 可先打印事实再以非零状态退出。"""
    def __init__(self, message, report):
        super().__init__(message)
        self.report = deepcopy(report)


def validate_stage(stage):
    if stage not in STAGES:
        raise ValueError('dataset_stage 必须显式为 pretrain 或 finetune')
    return stage


def _norm_label_mode(value):
    if isinstance(value, str) and value in LABEL_MODE_ALIASES:
        return LABEL_MODE_ALIASES[value]
    return value


def registration_defaults(label_mode):
    """按标签轨道返回独立默认值，调用方修改 stages 不会污染其它注册条目。"""
    label_mode = _norm_label_mode(label_mode)
    if label_mode not in LABEL_MODES:
        raise ValueError('label_mode 不属于 v3 显式枚举')
    return {'stages': ['pretrain', 'finetune'] if label_mode == 'full_label' else ['pretrain'],
            'quality_tier': 'standard'}


def _registration_entry(raw, templates, data_roots=None):
    """合并显式模板后才补轨道默认；原始 YAML 和模板对象始终保持原样。"""
    if not isinstance(raw, dict):
        raise ValueError('datasets 每项必须是映射')
    template = raw.get('metadata_template')
    if template is not None and (not isinstance(template, str) or template not in templates):
        raise ValueError(f'找不到显式 metadata_template: {template}')
    merged = {**deepcopy(templates.get(template, {})), **deepcopy(raw)}
    if 'label_mode' in merged:
        merged['label_mode'] = _norm_label_mode(merged['label_mode'])
    # DiffSinger 精简写法：仅给 raw_data_dir 时自动推导 dataset_name、transcriptions 与 audio_dir。
    if 'dataset_name' not in merged and isinstance(merged.get('raw_data_dir'), str) and merged.get('label_mode') in LABEL_MODES:
        roots = data_roots or DEFAULT_ROOTS
        root_prefix = Path(roots[merged['label_mode']])
        raw_path = Path(merged['raw_data_dir'])
        try:
            rel = raw_path.relative_to(root_prefix)
        except ValueError as error:
            raise ValueError(f'raw_data_dir 必须位于 {root_prefix.as_posix()} 下：{merged["raw_data_dir"]}') from error
        parts = rel.parts
        if not parts:
            raise ValueError(f'raw_data_dir 缺少数据集目录名：{merged["raw_data_dir"]}')
        merged['dataset_name'] = parts[0]
        sub = Path(*parts[1:]) if len(parts) > 1 else None
        if sub is not None:
            merged.setdefault('transcriptions', (sub / 'transcriptions.csv').as_posix())
            merged.setdefault('audio_dir', (sub / 'wavs').as_posix())
        if 'name' not in merged:
            slug_parts = [p for p in parts if p != 'raw'] or [parts[0]]
            merged['name'] = '_'.join(slug_parts)
        merged['raw_data_dir'] = (root_prefix / parts[0]).as_posix()
    defaults = registration_defaults(merged.get('label_mode'))
    for key, value in defaults.items():
        merged.setdefault(key, value)
    validate_sample_identity(merged)
    return merged


def validate_sample_identity(value, *, dataset_stage=None):
    """逐样本身份绝不设默认；精调只接受 full_label 且非 low 质量，stages 是完整许可列表。"""
    if not isinstance(value, Mapping) or not IDENTITY_FIELDS <= value.keys():
        raise ValueError('样本必须显式包含 dataset_name/label_mode/quality_tier/stages')
    name = value['dataset_name']
    stages = value['stages']
    if not isinstance(name, str) or not name.strip() or any(c in name for c in ('/', '\\', '\x00')) or name in ('.', '..'):
        raise ValueError('dataset_name 必须是明确的单层来源名称')
    if value['label_mode'] not in LABEL_MODES or value['quality_tier'] not in QUALITY_TIERS:
        raise ValueError('label_mode/quality_tier 不属于 v3 显式枚举')
    if (not isinstance(stages, (list, tuple)) or not stages
            or any(not isinstance(s, str) or s not in STAGES for s in stages)
            or len(set(stages)) != len(stages)):
        raise ValueError('stages 必须是无重复的非空阶段列表')
    if 'finetune' in stages and value['quality_tier'] == 'low':
        raise ValueError('finetune 禁止使用 quality_tier=low 来源')
    if 'finetune' in stages and value['label_mode'] != 'full_label':
        raise ValueError('finetune 仅接受 full_label；auto_vocal2midi2 禁止进入精调，包括 test_only')
    if dataset_stage is not None and validate_stage(dataset_stage) not in stages:
        raise ValueError('样本 stages 不许可当前 manifest.dataset_stage')
    return {key: deepcopy(value[key]) for key in sorted(IDENTITY_FIELDS)}


def _read_config(path):
    import yaml
    source = input_path(path)
    document = yaml.load(source.read_text(encoding='utf-8-sig'), Loader=_DatasetLoader)
    _plain_tree(document)
    if not isinstance(document, dict) or type(document.get('schema_version')) is not int or document.get('schema_version') != 3:
        raise ValueError('双轨数据注册仅接受 schema_version=3')
    allowed = {'schema_version', 'data_roots', 'quality_tiers', 'stage_label_modes', 'auto_labeling', 'datasets',
               'registration_templates', 'song_aliases', 'test_only', 'analysis', 'preprocessing',
               'dictionaries', 'global_phonemes', 'merged_phoneme_groups', 'binary_data_dir'}
    if set(document) - allowed or not isinstance(document.get('datasets'), list):
        raise ValueError('双轨注册包含未知顶层字段或缺少 datasets 列表')
    raw_roots = document.get('data_roots', DEFAULT_ROOTS)
    roots = {_norm_label_mode(k): v for k, v in raw_roots.items()} if isinstance(raw_roots, dict) else raw_roots
    if not isinstance(roots, dict) or set(roots) != set(LABEL_MODES):
        raise ValueError('data_roots 必须显式绑定 full_label 和 auto_vocal2midi2')
    test_only = document.get('test_only') is True
    if test_only and not source.resolve().is_relative_to((PROJECT_ROOT / 'artifacts').resolve()):
        raise ValueError('test_only 注册只能位于 artifacts 内')
    for mode, value in roots.items():
        root = input_path(value)
        if test_only:
            if not root.resolve().is_relative_to((PROJECT_ROOT / 'artifacts').resolve()):
                raise ValueError('门禁双根只能位于 artifacts 内')
        elif value != DEFAULT_ROOTS[mode]:
            raise ValueError('正式 data_roots 只能是 data/full_label 和 data/no_label')
        if root.is_symlink() or root.is_junction():
            raise ValueError('数据根不能使用目录链接别名')
    raw_modes = document.get('stage_label_modes', deepcopy(DEFAULT_STAGE_LABEL_MODES))
    modes = ({st: [_norm_label_mode(m) for m in vals] if isinstance(vals, list) else vals
              for st, vals in raw_modes.items()} if isinstance(raw_modes, dict) else raw_modes)
    if not isinstance(modes, dict) or set(modes) != set(STAGES):
        raise ValueError('stage_label_modes 必须同时声明 pretrain 和 finetune')
    for stage, values in modes.items():
        if (not isinstance(values, list) or not values
                or any(not isinstance(mode, str) or mode not in LABEL_MODES for mode in values)
                or len(set(values)) != len(values)):
            raise ValueError('stage_label_modes 必须为非空、无重复的合法标签轨道列表')
        if (not test_only or stage == 'finetune') and values != DEFAULT_STAGE_LABEL_MODES[stage]:
            raise ValueError(f'stage_label_modes.{stage} 固定为 {DEFAULT_STAGE_LABEL_MODES[stage]}')
    document['stage_label_modes'] = modes
    tiers = document.get('quality_tiers', {'pretrain': ['high', 'standard'], 'finetune': ['high', 'standard']})
    if not isinstance(tiers, dict) or set(tiers) != set(STAGES):
        raise ValueError('quality_tiers 必须为两个阶段分别声明允许质量')
    for stage, values in tiers.items():
        if not isinstance(values, list) or not values or len(values) != len(set(values)) or any(t not in QUALITY_TIERS for t in values):
            raise ValueError('阶段允许质量列表无效')
        if stage == 'finetune' and 'low' in values:
            raise ValueError('finetune 禁止包含 low 质量数据')
    templates = document.get('registration_templates', {})
    if not isinstance(templates, dict):
        raise ValueError('registration_templates 必须是显式名称到规则的映射')
    # 加载配置时即验证全部声明，包括目录尚为空或尚未挂载的来源；不能等到阶段筛选才拒绝。
    for raw in document['datasets']:
        _registration_entry(raw, templates, roots)
    from preprocessing.settings import preprocessing_options
    preprocessing_options(document.get('analysis', {}), document.get('preprocessing', {}))
    effective_auto_labeling(document.get('auto_labeling', {}))
    for raw in document['datasets']:
        merged = _registration_entry(raw, templates, roots)
        preprocessing_options(document.get('analysis', {}), document.get('preprocessing', {}),
            merged.get('analysis', {}), merged.get('preprocessing', {}))
        effective_auto_labeling(document.get('auto_labeling', {}), merged.get('auto_labeling', {}))
    document['data_roots'], document['quality_tiers'] = roots, tiers
    # 配置加载即查真实词典；非法共享符号在扫描/模型加载之前立即阻断。
    document['_phoneme_policy'] = normalize_phoneme_policy(document)
    return document, source


def resolve_prelabeled_no_label(source):
    """扫描和二值化共用相同的 raw 标注判定，避免先加载不需要的 TiFA 资源。"""
    from preprocessing.adapters import dataset_paths

    # 没有指定子目录时只识别约定的 raw/ 布局。根目录的 CSV 可能是旧报告，
    # 不能用它覆盖自动标注。显式指定子目录后也不能偷偷借用另一个 raw/。
    csv_name = source.get('transcriptions', 'transcriptions.csv')
    if '/' in csv_name or '\\' in csv_name:
        candidate = source
    else:
        candidate = {**source, 'transcriptions': 'raw/transcriptions.csv', 'audio_dir': 'raw/wavs'}
    csv_path, audio_dir = dataset_paths(candidate)
    return candidate if csv_path.is_file() and audio_dir.is_dir() else None


def scan_registry(config_path='configs/dataset.yaml'):
    """扫描两根直接子目录，并合并显式 YAML 条目或子目录 dataset.yaml 元数据。

    既有模板不会因目录同名而自动启用。registry_sha256 绑定配置、条目和发现
    状态；原音频和 CSV 的内容 SHA 由后续逐项缓存另行绑定。此函数不写输入。
    """
    document, config_file = _read_config(config_path)
    discovered, sidecar_entries, metadata_sha = [], [], {}
    for mode, value in document['data_roots'].items():
        root = input_path(value)
        for child in sorted(root.iterdir() if root.is_dir() else [], key=lambda p: p.name):
            if not child.is_dir():
                continue
            if child.is_symlink() or child.is_junction():
                raise ValueError('发现数据集目录链接，必须提供真实输入根')
            relative = child.relative_to(PROJECT_ROOT).as_posix()
            discovered.append({'dataset_name': child.name, 'label_mode': mode, 'raw_data_dir': relative})
            sidecar = child / 'dataset.yaml'
            if sidecar.is_file():
                import yaml
                metadata = yaml.load(sidecar.read_text(encoding='utf-8-sig'), Loader=_DatasetLoader)
                _plain_tree(metadata)
                if not isinstance(metadata, dict):
                    raise ValueError('dataset.yaml 必须是显式注册元数据映射')
                # 子目录和主配置使用同一套公开别名；仅规范轨道名称，仍须逐项
                # 核对真实扫描根和目录名，不允许借别名把无标签数据登记为精调来源。
                metadata['label_mode'] = _norm_label_mode(metadata.get('label_mode'))
                for key, expected in (('dataset_name', child.name), ('label_mode', mode)):
                    if metadata.get(key) != expected:
                        raise ValueError('子目录 dataset.yaml 与扫描根/名称不一致')
                sidecar_entries.append(metadata)
                metadata_sha[sidecar.relative_to(PROJECT_ROOT).as_posix()] = sha256_file(sidecar)
    discovered_keys = {(r['label_mode'], r['dataset_name']): r for r in discovered}
    entries, names, registered_keys, absent = [], set(), set(), []
    for raw in [*document['datasets'], *sidecar_entries]:
        merged = _registration_entry(raw, document.get('registration_templates', {}), document['data_roots'])
        identity = validate_sample_identity(merged)
        key = (identity['label_mode'], identity['dataset_name'])
        root_value = (Path(document['data_roots'][key[0]]) / key[1]).as_posix()
        # 目录归属来自声明的轨道；条目不得注入 ../v2 或其它隐式输入回退。
        if 'raw_data_dir' in merged and merged['raw_data_dir'] != root_value:
            raise ValueError('注册条目的 raw_data_dir 必须等于声明双根下的 dataset_name')
        name = merged.get('name', identity['dataset_name'])
        if name in names:
            raise ValueError(f'重复注册条目 name: {name}')
        names.add(name)
        extras = {'metadata_template', *IDENTITY_FIELDS, 'auto_labeling', 'source_identity', 'analysis', 'preprocessing'}
        base = {k: v for k, v in merged.items() if k not in extras}
        base.update(name=name, raw_data_dir=root_value)
        source = _normalize(base)
        source.update(identity)
        source['_song_aliases'] = deepcopy(document.get('song_aliases', {}))
        source['auto_labeling'] = effective_auto_labeling(document.get('auto_labeling', {}), merged.get('auto_labeling', {}))
        # G：全局/条目提取配置分开留存；阈值只绑定本条，不能绑死全库registry摘要。
        from preprocessing.settings import preprocessing_options
        source['preprocessing'] = preprocessing_options(
            document.get('analysis', {}), document.get('preprocessing', {}),
            merged.get('analysis', {}), merged.get('preprocessing', {}))
        source['registry_root'] = root_value
        source['_registry_test_only'] = document.get('test_only') is True
        origin = merged.get('source_identity')
        if origin is not None:
            if not isinstance(origin, dict) or set(origin) != {'file', 'sha256'}:
                raise ValueError('source_identity 必须显式绑定 file/sha256')
            origin_path = input_path(origin['file'])
            if sha256_file(origin_path) != origin['sha256']:
                raise ValueError('来源身份证明文件 SHA256 已变化')
            source['source_identity'] = deepcopy(origin)
            metadata_sha[origin['file']] = origin['sha256']
        if key not in discovered_keys:
            absent.append({'name': name, **identity, 'raw_data_dir': root_value})
        else:
            registered_keys.add(key)
            entries.append(source)
    pending = [r for r in discovered if (r['label_mode'], r['dataset_name']) not in registered_keys]
    # 自动标注使用的 G2P 扩展字典必须参与同一个合法全集，不能事后偷偷添加 Token。
    policy = deepcopy(document['_phoneme_policy'])
    external = {'zh': 'ds-zh-pinyin-lite.txt', 'ja': 'japanese_dict_full.txt', 'en': 'ds_cmudict-07b.txt'}
    for source in entries:
        if source['label_mode'] != 'auto_vocal2midi2':
            continue
        # 只有真正需要自动标注的来源才扩展词表。混合注册时其余自动来源仍逐一核验。
        if resolve_prelabeled_no_label(source) is not None:
            continue
        options = source['auto_labeling']
        tifa = Path(options.get('tifa_model_dir',
            str(Path(options.get('checkpoint_root', 'checkpoints/vocal2midi2')) / 'tifa-1.0-onnx')))
        for lang, name in external.items():
            # TiFA 默认前端会构造三语资源；只给已经声明字典的语言显式追加，避免隐式注册新语言。
            if lang in policy['dictionaries']:
                file = (tifa / 'dictionaries' / name).as_posix()
                if file not in policy['dictionaries'][lang]:
                    policy['dictionaries'][lang].append(file)
    policy = normalize_phoneme_policy(policy)
    report = {'schema_version': 3, 'config': config_file.relative_to(PROJECT_ROOT).as_posix(),
        'config_sha256': sha256_file(config_file), 'metadata_sha256': metadata_sha,
        'data_roots': document['data_roots'], 'test_only': document.get('test_only') is True,
        'discovered': discovered, 'discovered_count': len(discovered), 'registered_count': len(entries),
        'pending_registration': pending, 'absent_registered': absent, 'datasets': entries,
        'quality_tiers': document['quality_tiers'], 'stage_label_modes': document['stage_label_modes'],
        'phoneme_policy': policy,
        'counts_by_mode': {m: sum(r['label_mode'] == m for r in discovered) for m in LABEL_MODES}}
    report['registry_sha256'] = hashlib.sha256(canonical_json(report).encode('utf-8')).hexdigest()
    return report


def select_registered(registry, *, stage, dataset_names=None):
    """阶段许可、标签轨道、质量三项同时通过；未知名称、未注册和空集绝不回退。"""
    validate_stage(stage)
    wanted = None if dataset_names is None else ([dataset_names] if isinstance(dataset_names, str) else list(dataset_names))
    if wanted is not None and (not wanted or len(set(wanted)) != len(wanted)):
        raise ValueError('dataset_names 必须为无重复的非空显式名称列表')
    available = {r['dataset_name'] for r in registry['datasets']}
    if wanted is not None and set(wanted) - available:
        raise ValueError('指定 dataset_name 未注册或输入目录不存在: ' + ','.join(sorted(set(wanted) - available)))
    selected = [deepcopy(r) for r in registry['datasets'] if (wanted is None or r['dataset_name'] in wanted)
                and stage in r['stages']
                and r['label_mode'] in registry['stage_label_modes'][stage]
                and r['quality_tier'] in registry['quality_tiers'][stage]]
    if not selected:
        report = {**deepcopy(registry), 'dataset_stage': stage, 'selected_count': 0}
        raise EmptyStageError(f'双根发现 {registry["discovered_count"]} 个数据集，已注册 {registry["registered_count"]} 条；阶段 {stage} 命中0，禁止空集或回退旧库', report)
    return selected
