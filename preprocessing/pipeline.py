"""v3 双轨注册 -> 标准原始事件 -> RMVPE/ONNX -> 双 data 原子缓存。

完整 CSV 与自动 CSV 共用同一条二值化路径。来源、阶段、质量、身份和歌曲规则
来自显式注册；自动标注中间件仅写 work，正式双缓存可写 data/binary/<阶段>。
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path

from basics.phonemes import (resolve_phoneme_key, build_vocabulary, PHONEME_METADATA_FIELDS, phoneme_metadata)
from preprocessing import dataset_registry
from preprocessing.adapters import dataset_paths, iter_dataset
from preprocessing.dataset_config import claim_csv_source
from preprocessing.dataset_registry import (scan_registry, select_registered, validate_stage,
    validate_sample_identity, EmptyStageError)
from preprocessing.v3_contract import PROJECT_ROOT, input_path, positive_int, sha256_file, canonical_json
from preprocessing.v3_features import extract_features, alignment_from_events
from preprocessing.v3_cache import (_read_manifest_file, V3FeatureCache, FrozenFeatureReader, prepare_cache,
    prepare_from_base, load_manifest, load_item, validate_tables, _output_path, _atomic_write,
    _normalize_channel_policy, _channel_conversion_contract)


class AutoLabelPreparationError(ValueError):
    """失败的真实阶段保留报告，不能把空/部分输出伪装成已完成标准CSV。"""
    def __init__(self, message, report):
        super().__init__(message)
        self.report = deepcopy(report)


def _standardize_auto_result(report, source, output_dir):
    """消费 Schrodinger 的真实报告格式，并验证逐图来源及标准CSV/JSONL结果。

    报告的耗时/本次是否复用等字段不进入标签身份；稳定契约、源码、模型、
    CSV/JSONL/切片 SHA 进入 binding，避免纯续跑因计时变化而拒绝旧特征。
    """
    if not isinstance(report, dict):
        raise ValueError('auto_label_dataset 必须返回真实报告字典')
    test_only = report.get('test_only') is True and source.get('_registry_test_only') is True
    if report.get('test_only') and not test_only:
        raise ValueError('正式数据集禁止自动标注测试绑定')
    required = {'prepared_dataset', 'csv_path', 'jsonl_path', 'binding', 'output_files'}
    if (not required <= report.keys() or report.get('partial_run') is not False
            or report.get('completed_through') != 'word_note_alignment'
            or report.get('real_model_inference') is not True or report.get('errors')
            or report.get('accepted_count', 0) <= 0):
        raise AutoLabelPreparationError('自动标注没有完整有效结果；详见 ' + str(report.get('report_path', report.get('errors'))), report)
    binding = report['binding']
    if not isinstance(binding, str) or len(binding) != 64 or any(c not in '0123456789abcdef' for c in binding):
        raise ValueError('自动报告缺少真实绑定 SHA256')
    allowed = _output_path(output_dir)
    prepared = report['prepared_dataset']
    if not isinstance(prepared, dict) or prepared.get('raw_data_dir') != Path(output_dir).as_posix():
        raise ValueError('prepared_dataset 必须指向本次 work 输出根')
    csv_path, jsonl_path = input_path(report['csv_path']), input_path(report['jsonl_path'])
    audio_path = (allowed / prepared['audio_dir']).resolve()
    if (csv_path.name != 'transcriptions.csv' or not csv_path.is_file() or not jsonl_path.is_file()
            or not audio_path.is_dir() or not audio_path.is_relative_to(allowed.resolve())
            or not csv_path.resolve().is_relative_to(allowed.resolve())
            or not jsonl_path.resolve().is_relative_to(allowed.resolve())):
        raise ValueError('自动 CSV/JSONL/切片必须位于本次 work 自动标注目录内')
    if (allowed / prepared['transcriptions']).resolve() != csv_path.resolve():
        raise ValueError('prepared_dataset CSV 与报告不同')
    bound_files = {}
    for key in ('source_files', 'model_files', 'output_files'):
        files = report.get(key)
        if not isinstance(files, dict) or (not files and not test_only):
            raise ValueError('自动报告必须含非空 ' + key + ' SHA映射')
        for name, expected in files.items():
            path = input_path(name)
            if path.is_symlink() or path.is_junction() or sha256_file(path) != expected:
                raise ValueError('自动标注来源/结果SHA变化: ' + name)
            if key == 'output_files' and not path.resolve().is_relative_to(allowed.resolve()):
                raise ValueError('自动标注输出文件越出本次目录')
        if key != 'output_files':
            bound_files.update(files)
    for path in (csv_path, jsonl_path):
        name = path.relative_to(PROJECT_ROOT).as_posix()
        if name not in report['output_files']:
            raise ValueError('CSV/JSONL 不在原子结果 SHA 清单中')
    if not test_only:
        request = input_path(report['request_path'])
        content = json.loads(request.read_bytes())
        if (content.get('binding') != binding or hashlib.sha256(canonical_json(content.get('contract')).encode('utf-8')).hexdigest() != binding
                or content['contract'].get('source_files') != report['source_files']
                or content['contract'].get('model_files') != report['model_files']):
            raise ValueError('自动标注 request/源码/模型绑定与最终报告不一致')
    # 逐行仍检查原曲的 SHA、歌手及语言，按路径索引避免每片遍历全部原曲。
    raw_by_path = {raw['path']: raw for raw in report.get('raw_recordings', [])}
    if len(raw_by_path) != len(report.get('raw_recordings', [])):
        raise ValueError('自动报告原录音路径重复')
    origins = {}
    from preprocessing.adapters import _resolve_group
    from preprocessing.auto_label_contract import validate_events
    for line in jsonl_path.read_text(encoding='utf-8-sig').splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get('binding') != binding or row.get('dataset_name') != source['dataset_name']:
            raise ValueError('自动JSONL来源/绑定与注册不一致')
        validate_sample_identity(row)
        if any(row[key] != source[key] for key in ('stages', 'quality_tier', 'label_mode')):
            raise ValueError('自动JSONL阶段/质量不能覆盖显式注册许可')
        if not row.get('source_audio') or not row.get('source_audio_sha256'):
            raise ValueError('自动JSONL缺少原录音身份')
        raw = raw_by_path.get(row['source_audio'])
        if raw is None or raw['sha256'] != row['source_audio_sha256'] or raw['speaker'] != row['singer'] or raw['language'] != row['language']:
            raise ValueError('自动切片身份未绑定到显式原录音/歌手/语言')
        for kind in ('phone', 'note'):
            validate_events(row[kind + '_events'], row['duration'], kind=kind)
        name = row['csv']['name']
        if name in origins or row['csv']['source_audio'] != row['source_audio']:
            raise ValueError('自动JSONL重复切片或CSV来源身份不符')
        group, resolution = _resolve_group(source['group'], Path(row['source_audio']).stem,
                                           source.get('_song_aliases', {}), row['csv'])
        if row.get('group') != group or raw.get('group') != group:
            raise ValueError('自动JSONL/原录音歌组与注册规则不一致，禁止按内容索引重分歌曲')
        origins[name] = {'group': group, 'group_resolution': resolution, 'csv': row['csv'],
            'source_audio': row['source_audio'], 'source_audio_sha256': row['source_audio_sha256'],
            'source_start_sample': row['source_start_sample'], 'source_end_sample': row['source_end_sample'],
            'source_offset_s': row['source_offset_s'], 'confidence': row['confidence'],
            'audio_sha256': row['audio_sha256']}
        # G：保留原切片直接前驱与整曲增益证据，不能在转为统一CSV时丢失新元数据。
        from preprocessing.loudness import LOUDNESS_FIELDS
        for key in ('uid', 'prev_uid', 'source_start_s', 'source_end_s', 'duration', *LOUDNESS_FIELDS):
            if key in row:
                origins[name][key] = deepcopy(row[key])
    if len(origins) != report['accepted_count'] or report.get('csv_rows') != len(origins) or report.get('jsonl_rows') != len(origins):
        raise ValueError('自动报告accepted/CSV/JSONL行数不一致')
    active = deepcopy(source)
    active.update(root=Path(output_dir).as_posix(), transcriptions=prepared['transcriptions'],
        audio_dir=prepared['audio_dir'], speaker=deepcopy(prepared['speaker']), language=deepcopy(prepared['language']))
    for key in ('include_regex', 'exclude_regex'):
        active.pop(key, None)  # 原文件筛选已由标注器执行，不能对hash切片ID再次筛选。
    active['group'] = {'mode': 'column', 'column': 'source_audio', 'namespace': source['name'],
        'verified_song_identity': False, 'assumption': '适配中间键；最终从原录音按注册规则恢复'}
    stable = {'binding_sha256': binding, 'config_sha256': report.get('config_sha256'),
        'source_files': report.get('source_files', {}), 'model_files': report.get('model_files', {}),
        'bound_files': bound_files, 'output_files': report['output_files'],
        'accepted_count': len(origins), 'rejected_count': report.get('rejected_count', 0),
        'source_groups': {name: value['group'] for name, value in origins.items()},
        'test_only': test_only}
    return active, stable, origins


def _auto_label_target(output_dir, name):
    """将正式缓存的标注工作区映射至 work，按阶段与缓存子目录隔离断点。"""
    relative = _output_path(output_dir).relative_to(PROJECT_ROOT)
    # 已有 work 缓存保留其旧布局，避免中断续作失效。正式特征目录只放二值缓存，
    # 不能把切片、请求、日志等中间产物写入 data，也不能放宽标注器的输出约束。
    if relative.is_relative_to('data/binary'):
        relative = Path('work') / relative
    parent = relative / 'auto_labels'
    target = _output_path(parent / name).relative_to(PROJECT_ROOT)
    if target.parent != parent:
        raise ValueError('自动标注的注册名必须是单个目录名')
    return target.as_posix()


def _collect_catalogue(sources, output_dir, *, auto_labeler=None, tables=None, policy=None):
    """完整/自动CSV共用适配器；自动样本从原录音组划分，绝不按hash切片重分。"""
    catalogue, claims, audio_claims, reports = [], {}, {}, {}
    for source in sources:
        active, origins = source, None
        if source['label_mode'] == 'auto_vocal2midi2':
            prelabeled = dataset_registry.resolve_prelabeled_no_label(source)
            if prelabeled is not None:
                active = prelabeled
            else:
                if auto_labeler is None:
                    from preprocessing.auto_label import auto_label_dataset
                    auto_labeler = auto_label_dataset
                target = _auto_label_target(output_dir, source['name'])
                dataset = {**deepcopy(source), 'raw_data_dir': source['root']}
                options = deepcopy(source['auto_labeling'])
                if policy is not None:
                    for key in ('dictionaries', 'global_phonemes', 'merged_phoneme_groups'):
                        if key in options and options[key] != policy[key]:
                            raise ValueError('自动标注音素策略必须来自统一 dataset 配置: ' + key)
                        options[key] = deepcopy(policy[key])
                if tables is not None:
                    if 'vocabulary_path' in options:
                        raise ValueError('继承完整tables时请勿另给auto_labeling.vocabulary_path')
                    if 'vocabulary' in options and options['vocabulary'] != tables['vocabulary']:
                        raise ValueError('自动标注词表必须等于继承的完整vocabulary')
                    options['vocabulary'] = deepcopy(tables['vocabulary'])
                result = auto_labeler(dataset, options, target)
                active, reports[source['name']], origins = _standardize_auto_result(result, source, target)
        csv_path, _ = dataset_paths(active)
        claim_csv_source(claims, active, csv_path)
        identity = validate_sample_identity(source)
        count = 0
        for record in iter_dataset(active):
            count += 1
            audio = os.path.normcase(str(input_path(record['audio']).resolve()))
            if audio in audio_claims:
                raise ValueError('两个注册来源重复引用相同音频，不能重复监督或泄漏划分')
            audio_claims[audio] = source['name']
            record.update(identity)
            record['registry_name'] = source['name']
            record['preprocessing'] = deepcopy(source.get('preprocessing',{}))
            record['auto_labeling_options'] = deepcopy(source.get('auto_labeling',{}))
            # channel_policy 来自显式注册，适配器不会替调用者猜测声道语义。
            # 自动轨仍由原 worker 按同一源策略产生 mono 切片，此处不改其模型合同。
            record['channel_policy'] = _normalize_channel_policy(
                source.get('channel_policy', (source.get('preprocessing') or {}).get('channel_policy', 'reject')))
            if origins is not None:
                name = record['metadata']['source_name']
                if name not in origins:
                    raise ValueError('自动CSV切片不属于完整JSONL来源清单')
                original = origins[name]
                if (sha256_file(input_path(record['audio'])) != original['audio_sha256']
                        or record['singer'] != original['csv']['speaker'] or record['language'] != original['csv']['language']):
                    raise ValueError('自动切片音频/身份与JSONL不符')
                record['group'] = original['group']
                record['metadata']['group_resolution'] = original['group_resolution']
                record['metadata']['auto_origin'] = {k: v for k, v in original.items() if k not in ('csv', 'group_resolution')}
                record['metadata']['auto_label_binding_sha256'] = reports[source['name']]['binding_sha256']
            if sum(record['metadata']['ph_num']) != len(record['metadata']['phone_events']):
                raise ValueError('标准 CSV 的 sum(ph_num) 必须等于 len(ph_seq)')
            record['source_identity'] = source.get('source_identity')
            catalogue.append(record)
        if origins is not None and count != len(origins):
            raise ValueError('自动CSV和JSONL的有效样本数不同')
    return catalogue, reports


def _split_groups(catalogue, sources, *, validation_fraction, seed, parent_policy=None):
    """歌曲 hash 不依赖阶段/数量；显式前缀只作用于声明来源，不改其它来源。

    精调读取预训练完整分组绑定；已曝光的同一歌曲不允许改变 split，新增歌曲
    继续使用同一 hash/前缀规则。不同来源共享全局歌曲但显式分组冲突时拒绝。
    """
    groups = {r['group'] for r in catalogue}
    assignments = {g: 'valid' if int(hashlib.sha256(f'{seed}:{g}'.encode('utf-8')).hexdigest(), 16)
        < int(validation_fraction * (1 << 256)) else 'train' for g in groups}
    overrides = {}
    for source in sources:
        prefixes = source['test_prefixes']
        if not prefixes:
            continue
        records = [r for r in catalogue if r['registry_name'] == source['name']]
        def original_name(record):
            origin = record['metadata'].get('auto_origin')
            return Path(origin['source_audio']).stem if origin else record['metadata']['source_name']
        for prefix in prefixes:
            if not any(original_name(r).startswith(prefix) for r in records):
                raise ValueError('test_prefixes 没有实际命中: ' + source['name'] + ':' + prefix)
        valid = {r['group'] for r in records if any(original_name(r).startswith(p) for p in prefixes)}
        for group in {r['group'] for r in records}:
            value = 'valid' if group in valid else 'train'
            if group in overrides and overrides[group] != value:
                raise ValueError('共享歌曲组的显式 train/valid 声明冲突')
            overrides[group] = value
    assignments.update(overrides)
    if parent_policy is not None:
        if parent_policy.get('seed') != seed or parent_policy.get('validation_fraction') != validation_fraction:
            raise ValueError('精调歌曲划分的 seed/validation_fraction 必须与预训练完全相同')
        parent = parent_policy.get('group_assignments')
        if not isinstance(parent, dict):
            raise ValueError('预训练缓存缺少完整歌曲组划分绑定')
        for group in groups & parent.keys():
            if group in overrides and overrides[group] != parent[group]:
                raise ValueError('精调显式划分与预训练同歌曲 split 冲突')
            assignments[group] = parent[group]
    return assignments


def _read_parent_tables(tables_dir):
    """从预训练缓存读取完整 tables.json 及 split 身份，不接触旧状态或大data。"""
    root = input_path(tables_dir)
    path = root / 'tables.json'
    payload = path.read_bytes()
    value = json.loads(payload)
    if value.get('schema_version') != 3:
        raise ValueError('--tables-dir 只接受 v3 完整 tables.json')
    from preprocessing.v3_cache import read_tables_directory
    tables = read_tables_directory(tables_dir)
    table_sha = hashlib.sha256(payload).hexdigest()
    parent_policy = None
    manifest = root / 'manifest.json'
    source = {'tables_file': path.relative_to(PROJECT_ROOT).as_posix(), 'tables_sha256': table_sha}
    if manifest.is_file():
        parent = _read_manifest_file(manifest)
        if not parent.get('complete') or parent['tables_sha256'] != table_sha:
            raise ValueError('预训练完整清单/ID表未封口或绑定不同')
        if parent['dataset_stage'] != 'pretrain':
            raise ValueError('精调 --tables-dir 必须引用 pretrain 缓存，不能把另一精调冒称底模')
        parent_policy = (parent.get('registry') or {}).get('split_policy')
        source.update(manifest=manifest.relative_to(PROJECT_ROOT).as_posix(),
                      manifest_sha256=sha256_file(manifest), binding_sha256=parent['binding_sha256'])
    return tables, source, parent_policy


def _retain_tables(catalogue, tables):
    """只按名字追加新speaker；旧所有行保留，词表/语言 OOV 逐项明确拒绝。"""
    retained = validate_tables(tables)
    # 全局键和共享行完全沿用父词表，不从精调子集重新解释任何 ID。
    phones = {resolve_phoneme_key(r['language'], e['label'], retained['global_phonemes'])
              for r in catalogue for e in r['metadata']['phone_events'] if e['duration'] > 0}
    unknown_phones = sorted(phones - retained['vocabulary'].keys())
    unknown_languages = sorted({r['language'] for r in catalogue} - retained['languages'].keys())
    if unknown_phones or unknown_languages:
        raise ValueError(f'vocab/lang OOV 禁止跨阶段重建: vocabulary={unknown_phones}, languages={unknown_languages}')
    old_speakers = dict(retained['speakers'])
    additions = sorted({r['singer'] for r in catalogue} - old_speakers.keys())
    for name in additions:
        retained['speakers'][name] = len(retained['speakers'])
    return retained, {'retained_speaker_rows': old_speakers,
        'appended_speaker_rows': {name: retained['speakers'][name] for name in additions},
        'vocabulary_unchanged': True, 'languages_unchanged': True}


def prepare_registered(config_path='configs/dataset.yaml', *, stage, output_dir='work/v3_features',
        dataset_names=None, limit=None, tables=None, tables_dir=None, sample_rate=44100, hop_size=512,
        cpu_threads=2, validation_fraction=.1, seed=20261208, analyzer=None,
        rmvpe_extractor=None, auto_labeler=None, progress=None, vr_separator=None, cuda_workers=0,
        preprocessing_overrides=None, auto_labeling_overrides=None, incremental=False, remove_datasets=(),
        remove_uids=(), prune_removed=False, update_datasets=(), recompute_analysis_only=False, compact=False):
    """正式双轨入口；返回 manifest 路径、逐阶段数量与扫描/自动标注报告。

    默认 limit=None 代表所选注册集合全量；本地门禁须显式 limit。精调传入
    预训练完整 tables 可保持身份行号。词表缺项立即失败，不添加默认未知词。
    """
    import soundfile as sf
    validate_stage(stage)
    pure_maintenance = bool(remove_datasets or remove_uids or compact) and not (
        incremental or prune_removed or update_datasets or recompute_analysis_only)
    if pure_maintenance:
        if dataset_names is not None or limit is not None or auto_labeling_overrides or preprocessing_overrides:
            raise ValueError('纯删除/紧缩不能混用来源抽样或提取参数；更新请显式incremental')
        from preprocessing.v3_cache import maintain_cache
        return maintain_cache(output_dir, dataset_stage=stage, remove_datasets=remove_datasets,
                              remove_uids=remove_uids, compact=compact)
    if prune_removed and (dataset_names is not None or limit is not None):
        raise ValueError('prune-removed必须扫描完整阶段，不能与dataset-name/limit混用而误删未选择来源')
    sr, hop = positive_int(sample_rate, 'sample_rate'), positive_int(hop_size, 'hop_size')
    if limit is not None:
        positive_int(limit, 'limit')
    if type(seed) is not int or not 0 < validation_fraction < 1:
        raise ValueError('seed 必须为整数，validation_fraction 必须在 (0,1) 内')
    if tables is not None and tables_dir is not None:
        raise ValueError('tables 与 tables_dir 只能显式选择一个')
    parent_source, parent_policy, extension = None, None, None
    if stage == 'finetune' and tables is None and tables_dir is None:
        raise ValueError('finetune 必须提供预训练完整 --tables-dir 或完整 tables，禁止按子集重建')
    if tables_dir is not None:
        tables, parent_source, parent_policy = _read_parent_tables(tables_dir)
        if stage == 'finetune' and parent_policy is None:
            raise ValueError('正式精调 tables-dir 缺少预训练 manifest 的歌曲组划分绑定')
    output = _output_path(output_dir)
    registry = scan_registry(config_path)
    try:
        sources = select_registered(registry, stage=stage, dataset_names=dataset_names)
    except EmptyStageError:
        if not prune_removed or not (output/'manifest.json').is_file():
            raise
        # 用户删除了最后一个来源时，允许维护成完整零项缓存；训练空集仍明确阻断。
        previous = _read_manifest_file(output/'manifest.json')
        from preprocessing.v3_cache import maintain_cache
        return maintain_cache(output_dir, dataset_stage=stage,
                              remove_uids=tuple(previous['items']), compact=compact)
    known_update_names = {name for source in sources for name in (source['name'],source['dataset_name'])}
    if set(update_datasets) - known_update_names:
        raise ValueError('update-dataset不属于本次阶段已注册来源：'+str(sorted(set(update_datasets)-known_update_names)))
    from preprocessing.settings import preprocessing_options
    for source in sources:
        source['preprocessing']=preprocessing_options(source.get('preprocessing',{}),preprocessing_overrides or {})
        if auto_labeling_overrides:
            from preprocessing.dataset_config import effective_auto_labeling
            source['auto_labeling'] = effective_auto_labeling(source['auto_labeling'], auto_labeling_overrides)
    # 现有三表是增量操作的身份锚，新增歌手只追加；词表与语言不从子集重建。
    current_path=output/'manifest.json'
    mutation=bool(incremental or remove_datasets or remove_uids or prune_removed or update_datasets or recompute_analysis_only or compact)
    if mutation and current_path.exists() and tables is None:
        previous=_read_manifest_file(current_path)
        if previous['dataset_stage']!=stage:raise ValueError('增量不允许跨阶段')
        tables=previous['tables']
        parent_policy=(previous.get('registry') or {}).get('split_policy')

    policy = registry['phoneme_policy']
    if tables is not None:
        tables = validate_tables(tables)
        if (tables['global_phonemes'] != policy['global_phonemes']
                or tables['merged_phoneme_groups'] != policy['merged_phoneme_groups']):
            raise ValueError('跨阶段 global_phonemes/merged_phoneme_groups 与预训练词表不同，禁止重编号')
        if tables_dir is not None and not tables['dictionary_sha256']:
            raise ValueError('跨阶段 tables-dir 缺少真实词典身份，必须重新生成 pretrain')
        if tables['dictionary_sha256'] and tables['dictionary_sha256'] != policy['dictionary_sha256']:
            raise ValueError('继承词表的真实词典身份变化，禁止复用；需从预训练重新建表')
        tables['dictionary_sha256'] = deepcopy(policy['dictionary_sha256'])
        for key in tables['vocabulary']:
            if key == '<pad>' or key in tables['global_phonemes']:
                continue
            lang, phone = key.split(':')
            if phone not in policy['phonemes_by_language'].get(lang, ()):
                raise ValueError('继承词表包含当前真实词典之外的音素: ' + key)
    selections = {r['auto_labeling'].get('rmvpe_model', 'checkpoints/rmvpe/model.pt') for r in sources}
    if len(selections) != 1:
        raise ValueError('所选来源声明不同RMVPE模型，不能混合连续F0来源')
    selected_model = next(iter(selections))
    vr_models = {r['preprocessing']['vr_checkpoint'] for r in sources}
    if len(vr_models) != 1:
        raise ValueError('所选来源声明不同VR模型，不能混合未绑定的高频标签')
    selected_preprocessing = preprocessing_options(preprocessing_overrides or {},
        {'vr_checkpoint': next(iter(vr_models))})
    from preprocessing.rmvpe import RMVPEExtractor, DEFAULT_PT, DEFAULT_ONNX
    if selected_model not in (DEFAULT_PT, DEFAULT_ONNX):
        raise ValueError('rmvpe_model仅接受指定PT或经等价门禁的指定ONNX，禁止静默忽略')
    if rmvpe_extractor is not None and rmvpe_extractor.binding['model'] != selected_model:
        raise ValueError('传入RMVPE与配置rmvpe_model不同')
    # 准入在prepare_cache执行；这里不为仅做CSV/注册验证而实载权重。
    output.mkdir(parents=True, exist_ok=True)
    catalogue, auto_reports = _collect_catalogue(sources, output_dir, auto_labeler=auto_labeler, tables=tables, policy=policy)
    if not catalogue:
        raise EmptyStageError('阶段注册条目存在，但 CSV/自动标注没有任何有效录音，禁止发布空缓存',
            {**registry, 'dataset_stage': stage, 'selected_count': 0, 'auto_reports': auto_reports})
    # 所有标签（包括零时长标签）都要属于显式词典，不能因未造帧而漏过拼写错误。
    # 与对齐阶段使用同一套规范键。句级语言只给裸音素提供默认值，
    # 显式 ja/ka 或 ja:ka 必须查日语词典，不能按整串去查主语种。
    legal = set(policy['global_phonemes'])
    legal.update(f'{language}:{phone}' for language, phones in policy['phonemes_by_language'].items()
                 for phone in phones)
    for record in catalogue:
        lang = record['language']
        if lang not in policy['phonemes_by_language']:
            raise ValueError('来源 language 未配置显式词典: ' + lang)
        bad = sorted({event['label'] for event in record['metadata']['phone_events']
                      if resolve_phoneme_key(lang, event['label'], policy['global_phonemes']) not in legal})
        if bad:
            raise ValueError(f'原始/自动标注音素不在对应语种合法词典中: {lang}:{bad}')
    if tables is None:
        vocabulary = build_vocabulary(policy['phonemes_by_language'], policy['global_phonemes'], policy['merged_phoneme_groups'])
        speakers = sorted({r['singer'] for r in catalogue})
        # 语言表覆盖完整字典全集，避免精调首次启用已预留语种时误报语言 OOV。
        languages = sorted(policy['phonemes_by_language'])
        tables = {'vocabulary': vocabulary, 'speakers': {name: i for i, name in enumerate(speakers)},
            'languages': {name: i for i, name in enumerate(languages)},
            **phoneme_metadata(vocabulary, policy['global_phonemes'], policy['merged_phoneme_groups'], policy['dictionary_sha256'])}
    tables, extension = _retain_tables(catalogue, tables)
    assignments = _split_groups(catalogue, sources, validation_fraction=validation_fraction, seed=seed, parent_policy=parent_policy)
    selected = catalogue if limit is None else catalogue[:limit]
    # 按文件而非按行计算摘要。原写法即使字典键重复，也会为每个样本重读整份 CSV。
    csv_files = {r['metadata']['source_csv'] for r in selected}
    digests = {name: sha256_file(input_path(name)) for name in sorted(csv_files)}
    records = []
    for original in selected:
        if original['singer'] not in tables['speakers'] or original['language'] not in tables['languages']:
            raise ValueError('显式歌手/语言不在完整 tables 中，拒绝重新编号')
        info = sf.info(input_path(original['audio']))
        channel_policy = _normalize_channel_policy(
            original.get('channel_policy', (original.get('preprocessing') or {}).get('channel_policy', 'reject')))
        channel_conversion = _channel_conversion_contract(channel_policy, info.channels)
        num_samples = (info.frames * sr + info.samplerate - 1) // info.samplerate
        align = alignment_from_events(original['metadata']['phone_events'], original['metadata']['note_events'],
            num_samples=num_samples, vocabulary=tables['vocabulary'], speaker_id=tables['speakers'][original['singer']],
            language_id=tables['languages'][original['language']], language=original['language'],
            sample_rate=sr, hop_size=hop, global_phonemes=tables['global_phonemes'])
        records.append({'uid': original['uid'], 'audio': original['audio'], 'alignment': align,
            'preprocessing':original['preprocessing'], 'duration_seconds':info.frames/info.samplerate,
            'channel_policy': channel_policy,
            **validate_sample_identity(original), 'split': assignments[original['group']], 'source_record': {
                'dataset_name': original['dataset_name'], 'registry_name': original['registry_name'],
                'source_name':original['metadata']['source_name'],
                'source_audio':original['metadata'].get('source_audio') or original['audio'],
                'source_start_s':original['metadata'].get('source_start_s'),
                'source_end_s':original['metadata'].get('source_end_s'),
                'auto_labeling_options':original['auto_labeling_options'],
                'neighbor_max_gap_seconds':original['preprocessing']['neighbor_max_gap_seconds'],
                'registry_sha256': registry['registry_sha256'], 'source_identity': original.get('source_identity'), 'source_csv': original['metadata']['source_csv'],
                'csv_sha256': digests[original['metadata']['source_csv']],
                'source_row': original['metadata']['source_row'], 'group': original['group'],
                'channel_policy': channel_policy, 'source_channels': int(info.channels),
                'source_sample_rate': int(info.samplerate), 'channel_conversion': channel_conversion,
                'speaker': original['singer'], 'language': original['language'],
                'identity_resolution': original['metadata'].get('speaker_resolution'),
                'group_identity_verified': original['metadata']['group_resolution']['identity_verified'],
                'auto_label_binding_sha256': original['metadata'].get('auto_label_binding_sha256'),
                'auto_origin': original['metadata'].get('auto_origin')}})
    from preprocessing.neighbors import attach_neighbors
    attach_neighbors(records)
    binding = {'registry_sha256': registry['registry_sha256'], 'config': registry['config'],
        'config_sha256': registry['config_sha256'], 'test_only': registry['test_only'],
        'dataset_names': sorted({r['dataset_name'] for r in records}),
        'parent_tables': parent_source, 'table_extension': extension,
        'phoneme_policy': deepcopy(policy),
        'channel_policies': {source['name']: _normalize_channel_policy(
            source.get('channel_policy', (source.get('preprocessing') or {}).get('channel_policy', 'reject')))
                             for source in sources},
        'split_policy': {'seed': seed, 'validation_fraction': validation_fraction,
                         'group_assignments': assignments}, 'auto_reports': auto_reports}
    result = prepare_cache(records, output_dir, dataset_stage=stage, tables=tables, sample_rate=sr, hop_size=hop,
        analyzer=analyzer, rmvpe_extractor=rmvpe_extractor, rmvpe_model_path=selected_model, cpu_threads=cpu_threads,
        registry_binding=binding, progress=progress,vr_separator=vr_separator,cuda_workers=cuda_workers,
        preprocessing_options=selected_preprocessing,incremental=incremental,remove_datasets=remove_datasets,
        remove_uids=remove_uids,prune_removed=prune_removed,update_datasets=update_datasets,
        recompute_analysis_only=recompute_analysis_only,compact=compact)
    result.update(dataset_stage=stage, registry_sha256=registry['registry_sha256'],
        scan_counts=registry['counts_by_mode'], selected_datasets=binding['dataset_names'],
        selected_catalogue_items=len(catalogue), splits={s: sum(r['split'] == s for r in records) for s in ('train', 'valid', 'test')})
    _atomic_write(output / 'prepare_report.json', (canonical_json(result) + '\n').encode('utf-8'))
    return result


# prepare 是正式双根入口；低层 records API 明确保留为 prepare_cache。
prepare = prepare_registered
prepare_from_csv = prepare_registered


def main(argv=None):
    """扫描可单独执行；开始二值化必须显式 --stage，空阶段输出报告并失败。"""
    parser = argparse.ArgumentParser(description='v3 双轨注册/RMVPE 特征准备，原始输入只读')
    parser.add_argument('--config', default='configs/dataset.yaml')
    parser.add_argument('--stage', choices=('pretrain', 'finetune'))
    parser.add_argument('--scan-only', action='store_true')
    parser.add_argument('--dataset-name', action='append', dest='dataset_names')
    parser.add_argument('--output', help='省略时读取 dataset.yaml 的 binary_data_dir，并追加 pretrain/finetune 阶段名')
    parser.add_argument('--limit', type=int)
    parser.add_argument('--tables-dir', help='预训练缓存目录，内含完整 tables.json 与 manifest.json；finetune必需')
    parser.add_argument('--cpu-threads', type=int, default=2)
    parser.add_argument('--cuda-workers', type=int, default=0,
        help='显式采用 CUDA 双图、PT 基频和 VR；给出 CPU 后处理进程数，0 沿用串行')
    parser.add_argument('--incremental',action='store_true')
    parser.add_argument('--remove-dataset',action='append',dest='remove_datasets',default=[])
    parser.add_argument('--remove-uid',action='append',dest='remove_uids',default=[])
    parser.add_argument('--prune-removed',action='store_true')
    parser.add_argument('--update-dataset',action='append',dest='update_datasets',default=[])
    parser.add_argument('--recompute-analysis-only',action='store_true')
    parser.add_argument('--compact',action='store_true')
    parser.add_argument('--vr-checkpoint')
    parser.add_argument('--vr-device',choices=('cpu','cuda','auto'))
    # 显式覆盖声道策略；省略时保留 dataset.yaml 的配置，不能覆盖为默认 reject。
    parser.add_argument('--channel-policy', choices=('reject', 'mean'))
    for name in ('minimum-rms-dbfs','min-observation-quality','neighbor-max-gap-seconds',
                 'minimum-seconds','target-min-seconds','maximum-seconds','long-silence-seconds',
                 'breath-lead-seconds','silence-threshold-db','min-silence-hop-ms','max-sil-kept-ms',
                 'asr-chunk-seconds','min-asr-probability','min-tifa-similarity','onset-tolerance',
                 'game-boundary-threshold','game-estimator-threshold','target-lufs','peak-ceiling-dbfs','max-gain-db'):
        parser.add_argument('--'+name,type=float)
    for name in ('asr-memory-chunks','max-decode-tokens','game-boundary-radius'):
        parser.add_argument('--'+name,type=int)
    parser.add_argument('--loudness-norm-enabled',action=argparse.BooleanOptionalAction,default=None)
    parser.add_argument('--game-steps',type=float,nargs='+')
    args = parser.parse_args(argv)
    if args.scan_only:
        report = scan_registry(args.config)
        print(canonical_json(report), flush=True)
        return report
    if args.stage is None:
        parser.error('二值化必须显式指定 --stage pretrain|finetune')
    pure_maintenance = bool(args.remove_datasets or args.remove_uids or args.compact) and not (
        args.incremental or args.prune_removed or args.update_datasets or args.recompute_analysis_only)
    if args.stage == 'finetune' and not args.tables_dir and not pure_maintenance:
        parser.error('finetune 必须指定预训练完整 --tables-dir，禁止按子集重建 ID 表')
    # CLI 默认缓存优先读取 dataset.yaml 中的 binary_data_dir，省略时按阶段输出。
    if args.output is not None:
        output_dir = args.output
    else:
        import yaml
        doc = yaml.safe_load(input_path(args.config).read_text(encoding='utf-8-sig')) or {}
        base_bin = doc.get('binary_data_dir') if isinstance(doc, dict) else None
        output_dir = f'{str(base_bin).rstrip("/")}/{args.stage}' if isinstance(base_bin, str) and base_bin.strip() else f'work/data/{args.stage}'
    from preprocessing.settings import DEFAULTS
    overrides={key:getattr(args,key) for key in DEFAULTS if getattr(args,key) is not None}
    auto_names=('minimum_seconds','target_min_seconds','maximum_seconds','long_silence_seconds','breath_lead_seconds',
        'silence_threshold_db','min_silence_hop_ms','max_sil_kept_ms','asr_chunk_seconds','asr_memory_chunks',
        'max_decode_tokens','min_asr_probability','min_tifa_similarity','onset_tolerance','game_boundary_threshold',
        'game_boundary_radius','game_estimator_threshold','game_steps','loudness_norm_enabled','target_lufs','peak_ceiling_dbfs','max_gain_db')
    auto_overrides={key:getattr(args,key) for key in auto_names if getattr(args,key) is not None}
    try:
        result = prepare_registered(args.config, stage=args.stage, output_dir=output_dir,
            dataset_names=args.dataset_names, limit=args.limit, tables_dir=args.tables_dir, cpu_threads=args.cpu_threads, cuda_workers=args.cuda_workers,
            progress=lambda event: print(canonical_json(event), flush=True),
            preprocessing_overrides=overrides,auto_labeling_overrides=auto_overrides,incremental=args.incremental,
            remove_datasets=args.remove_datasets,remove_uids=args.remove_uids,prune_removed=args.prune_removed,
            update_datasets=args.update_datasets,recompute_analysis_only=args.recompute_analysis_only,compact=args.compact)
    except AutoLabelPreparationError as error:
        print(canonical_json({'status': 'blocked_auto_label', 'error': str(error), 'report': error.report}), flush=True)
        raise SystemExit(3) from error
    except EmptyStageError as error:
        print(canonical_json({'status': 'blocked_empty_stage', 'error': str(error), 'report': error.report}), flush=True)
        raise SystemExit(2) from error
    print(canonical_json(result), flush=True)
    return result


__all__ = ['extract_features', 'alignment_from_events', 'scan_registry', 'prepare_registered',
    'prepare', 'prepare_cache', 'V3FeatureCache', 'FrozenFeatureReader', 'load_manifest', 'load_item']

if __name__ == '__main__':
    main()
