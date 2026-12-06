"""显式准备真实乐谱数据：独立时间轴、完整音频覆盖、歌曲组划分与可回滚发布。"""
from __future__ import annotations

from bisect import bisect_right
from contextlib import closing
from copy import deepcopy
import threading
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
from typing import Any
from uuid import uuid4

import numpy as np

from basics.config import Config, PROJECT_ROOT, config_fingerprint, config_from_dict, project_path
from basics.controls import feature_registry_hash as registry_hash
from preprocessing.adapters import dataset_paths, iter_dataset, relative_project_path
from preprocessing.dataset_config import claim_csv_source, load_sources
from training.data import table_fingerprint, validate_feature_arrays
from utils.progress import Progress, write_message
from preprocessing.indexed_cache import FeatureCache
from preprocessing.parallel import ordered_bounded_map, SerializedPitch

_GENERATOR = 'Chaosinger.v2.preprocessing.pipeline'
_BUILD_FILES = {'features', 'features.data', 'train.jsonl', 'valid.jsonl', 'vocabulary.json', 'speakers.json',
                'languages.json', 'report.json'}


def _file_digest(path):
    """顺序分块读取，避免为权重或长录音再分配完整副本。"""
    with Path(path).open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


class PreparationError(RuntimeError):
    """失败时提供诊断报告路径；有错误的新数据集绝不替换已确认的旧工程。"""

    def __init__(self, message: str, report_path: str):
        super().__init__(f'{message}；报告：{report_path}')
        self.report_path = report_path


def _write_json(path: Path, value: Any) -> None:
    with path.open('w', encoding='utf-8', newline='\n') as handle:
        json.dump(value, handle, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        handle.write('\n')


def _load_sources(config_path: str | Path, dataset_names) -> list[dict[str, Any]]:
    """兼容现有入口；简明 YAML 由纯配置层展开，不在加载阶段访问语料。"""
    return load_sources(config_path, dataset_names)


def _claim_record_audio(seen: dict[str, str], record: dict[str, Any]) -> None:
    """筛选可以共享 CSV，但同一真实音频只能归入一个来源，不能重复加权或跨组泄漏。"""
    key = os.path.normcase(str(project_path(record['audio'])))
    if key in seen:
        raise ValueError(f'重复音频引用，已由 {seen[key]} 使用；请修正条目的筛选条件')
    seen[key] = record['uid']


def _split_groups(records: list[dict[str, Any]], seed: int, fraction: float,
                  *, sources: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    """前缀显式选验证歌曲，或沿用稳定哈希；两种模式都只在完整歌曲组上划分。"""
    groups = sorted({record['group'] for record in records})
    if len(groups) < 2:
        raise ValueError('独立歌曲组不足 2，不能同时产生非空 train/valid；请核实曲目和 aliases')
    hashes = {group: hashlib.sha256(f'Chaosinger-v2:{seed}\0{group}'.encode('utf-8')).hexdigest()
              for group in groups}
    requested = {source['name']: source.get('test_prefixes', []) for source in (sources or [])
                 if source.get('test_prefixes')}
    matched = {name: {prefix: 0 for prefix in prefixes} for name, prefixes in requested.items()}
    valid_groups, directly_selected = set(), 0
    if requested:
        for record in records:
            name = record['metadata']['source_name']
            hits = [prefix for prefix in requested.get(record['dataset'], []) if name.startswith(prefix)]
            for prefix in hits:
                matched[record['dataset']][prefix] += 1
            if hits:
                valid_groups.add(record['group'])
                directly_selected += 1
        unmatched = [f'{dataset}:{prefix}' for dataset, prefixes in matched.items()
                     for prefix, count in prefixes.items() if not count]
        if unmatched:
            raise ValueError(f'test_prefixes 没有匹配录音，请检查原 name：{unmatched}')
        assignments = {group: 'valid' if group in valid_groups else 'train' for group in groups}
        if len(set(assignments.values())) < 2:
            raise ValueError('test_prefixes 按完整歌曲组扩展后 train/valid 为空；请调整前缀或核实歌曲分组')
    else:
        threshold = int(fraction * (1 << 256))
        assignments = {group: 'valid' if int(hashes[group], 16) < threshold else 'train' for group in groups}
    corrections = []
    if 'valid' not in assignments.values():
        group = min(groups, key=lambda item: (hashes[item], item))
        assignments[group] = 'valid'
        corrections.append({'group': group, 'reason': 'ensure_nonempty_valid_minimum_hash'})
    if 'train' not in assignments.values():
        group = max(groups, key=lambda item: (hashes[item], item))
        assignments[group] = 'train'
        corrections.append({'group': group, 'reason': 'ensure_nonempty_train_maximum_hash'})
    return {'algorithm': 'test_prefixes_song_group_v1' if requested else 'sha256_song_group_threshold_v1',
            'seed': seed, 'validation_fraction': None if requested else fraction,
            'prefix_matches': matched, 'prefix_matched_recordings': directly_selected,
            'group_expanded_valid_recordings': sum(assignments[record['group']] == 'valid' for record in records) if requested else 0,
            'groups': {group: {'split': assignments[group], 'sha256': hashes[group]} for group in groups},
            'nonempty_corrections': corrections,
            'all_song_identities_verified': all(r['metadata']['group_resolution']['identity_verified'] for r in records),
            'generalization_status': 'song_groups_require_independent_catalogue_audit',
            'unverified_group_recordings': sum(not r['metadata']['group_resolution']['identity_verified'] for r in records)}


def _phrase_ranges(record: dict[str, Any], num_samples: int, sample_rate: int, hop: int,
                   minimum_seconds: float, maximum_seconds: float) -> list[dict[str, Any]]:
    """连续覆盖整个已加载波形；优先休止/音素/音符边界，必要时截断持续事件。"""
    minimum = max(hop, math.ceil(minimum_seconds * sample_rate))
    maximum = math.floor(maximum_seconds * sample_rate)
    # minimum约束长录音内部的切分，不能据此丢弃本身合法的完整短录音。
    # 至少一帧、完整覆盖与maximum上限仍由本函数统一检查；绝不补造采样。
    if num_samples < hop or maximum < hop:
        raise ValueError('录音或最大乐句不足一帧；不能补造发声帧')
    candidates: dict[int, tuple[int, str]] = {}
    for kind, events in (('phone', record['metadata']['phone_events']), ('note', record['metadata']['note_events'])):
        for event in events:
            if event['duration'] <= 0:
                continue
            pause = event.get('rest', False) or (kind == 'phone' and event['label'].casefold() in ('sp', 'ap', 'sil', 'pau'))
            priority = 3 if pause else 2 if kind == 'phone' else 1
            for value in (event['start'], event['end']):
                point = round(value * sample_rate / hop) * hop
                if 0 < point < num_samples and priority > candidates.get(point, (0, ''))[0]:
                    candidates[point] = (priority, f'{kind}_{"pause" if pause else "event"}_boundary_snapped_to_hop')
    ordered = sorted(candidates)
    result, start = [], 0
    while start < num_samples:
        if num_samples - start <= maximum:
            end, reason = num_samples, 'recording_end_all_samples_preserved'
        else:
            # 内部边界落在 hop 网格；把余量留给最后一句，避免最后剩一小段被悄悄丢弃。
            cap = ((start + maximum) // hop) * hop
            cap = min(cap, ((num_samples - minimum) // hop) * hop)
            if cap <= start or cap - start < minimum:
                raise ValueError('当前 min/max/hop 无法生成完整且非空的连续乐句覆盖')
            low = start + max(minimum, int(.6 * maximum))
            points = ordered[bisect_right(ordered, low - 1):bisect_right(ordered, cap)]
            if points:
                end = max(points, key=lambda point: (candidates[point][0], point))
                reason = candidates[end][1]
            else:
                end, reason = cap, 'maximum_duration_cut_inside_event_if_needed'
        if end <= start or end - start > maximum or (end - start) // hop < 1:
            raise ValueError('乐句边界没有满足最大秒数或非空帧要求')
        result.append({'start_sample': start, 'end_sample': end, 'cut_reason': reason})
        start = end
    if result[0]['start_sample'] != 0 or result[-1]['end_sample'] != num_samples:
        raise ValueError('切片未覆盖完整波形')
    if any(left['end_sample'] != right['start_sample'] for left, right in zip(result, result[1:])):
        raise ValueError('切片存在采样缺口或重复覆盖')
    if sum((item['end_sample'] - item['start_sample']) // hop for item in result) != num_samples // hop:
        raise ValueError('切片后总帧数与完整音频 floor(samples/hop) 不一致')
    return result


def _nonphonated_annotation_tail(record, seconds):
    """仅允许音频之外是原标签AP/SP/静音及休止的尾段，不容忍发声标签越界。

    不裁音频、不缩放音符、不改CSV；源事件继续保存在metadata，只有实际
    存在采样的区域进入帧映射。缺失的尾部永远不会补零成为训练目标。
    """
    ends = [record['metadata'][f'{kind}_total_seconds'] for kind in ('phone', 'note')]
    if any(end < seconds - 1e-7 for end in ends):
        return False
    for kind in ('phone', 'note'):
        events = [e for e in record['metadata'][f'{kind}_events']
                  if e['duration'] > 0 and e['end'] > seconds + 1e-7]
        if any(not (e['rest'] if kind == 'note' else
                    e['label'].casefold() in ('ap', 'sp', 'sil', 'pau')) for e in events):
            return False
    return True


def _slice_events(events: list[dict[str, Any]], start: float, end: float, *, final: bool) -> list[dict[str, Any]]:
    """保留源事件时标和零事件；切在边界的零事件只归入后一片，录音结尾归末片。"""
    result = []
    for event in events:
        zero = event['duration'] == 0
        belongs = start <= event['start'] < end or (final and event['start'] == end)
        if (zero and belongs) or (not zero and event['end'] > start and event['start'] < end):
            item = dict(event)
            item.update(segment_start=max(start, event['start']) - start,
                        segment_end=min(end, event['end']) - start,
                        clipped_left=event['start'] < start, clipped_right=event['end'] > end)
            result.append(item)
    return result


def _event_frame_indices(events: list[dict[str, Any]], times: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """半开时间区间映射，音素与音符分别计算；不依赖 ph_num 或另一条时间轴帧数。"""
    if not events:
        return np.zeros(len(times), dtype=np.int64), np.zeros(len(times), dtype=bool)
    starts = np.asarray([event['start'] for event in events], dtype=np.float64)
    ends = np.asarray([event['end'] for event in events], dtype=np.float64)
    indices = np.searchsorted(ends, times, side='right')
    safe = np.minimum(indices, len(events) - 1)
    known = (indices < len(events)) & (times >= starts[safe]) & (times < ends[safe])
    return safe.astype(np.int64), known


def _make_features(record: dict[str, Any], segment: dict[str, Any], waveform: np.ndarray,
                   mel_extractor, pitch_extractor, spec, tables: dict[str, dict[str, int]],
                   *, final: bool, rest_voicing_policy: str = 'mask',
                   progress: Progress | None = None) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    import torch

    left, right = segment['start_sample'], segment['end_sample']
    start, end = left / spec.sample_rate, right / spec.sample_rate
    samples = np.ascontiguousarray(waveform[left:right], dtype=np.float32)
    frames = int(samples.size // spec.hop_size)
    # 子阶段只更新当前工作说明；乐句计数由调用方在 NPZ 安全读回后推进。
    if progress is not None:
        progress.set_postfix(阶段='Mel')
    # 完整波形交给 API；余下不足 hop 的采样保留在来源范围，不裁掉传给提取器的音频。
    with torch.inference_mode():
        mel = mel_extractor(torch.from_numpy(samples).unsqueeze(0)).squeeze(0).detach().cpu().numpy().astype(np.float32)
    if mel.shape != (frames, spec.num_mels):
        raise ValueError('MelSpectrogram 没有遵守 floor(samples/hop) 的时间轴契约')
    if progress is not None:
        progress.set_postfix(阶段='RMVPE')
    f0 = np.asarray(pitch_extractor.extract(samples, spec.sample_rate, frames, spec.hop_size), dtype=np.float32)
    if f0.shape != (frames,):
        raise ValueError('RMVPEPitch 没有遵守约定的目标帧数；不能截短乐谱或 mel 来迁就')
    if progress is not None:
        progress.set_postfix(阶段='帧对齐与标注')
    times = start + np.arange(frames, dtype=np.float64) * (spec.hop_size / spec.sample_rate)
    phone_events = _slice_events(record['metadata']['phone_events'], start, end, final=final)
    note_events = _slice_events(record['metadata']['note_events'], start, end, final=final)
    phones = [event for event in phone_events if event['duration'] > 0]
    notes = [event for event in note_events if event['duration'] > 0]
    phone_index, phone_mask = _event_frame_indices(phones, times)
    note_index, note_mask = _event_frame_indices(notes, times)
    tokens = np.asarray([tables['vocabulary'][f'{record["language"]}:{event["label"]}'] for event in phones], dtype=np.int64)
    mel2ph = np.where(phone_mask, phone_index + 1, 0).astype(np.int64)
    phone_phase = np.zeros(frames, dtype=np.float32)
    for index, event in enumerate(phones):
        selected = phone_mask & (phone_index == index)
        phone_phase[selected] = np.clip((times[selected] - event['start']) / event['duration'], 0, 1)
    note_midi = np.zeros(frames, dtype=np.float32)
    note_rest = np.ones(frames, dtype=bool)
    note_phase = np.zeros(frames, dtype=np.float32)
    note_duration = np.zeros(frames, dtype=np.float32)
    for index, event in enumerate(notes):
        selected = note_mask & (note_index == index)
        note_rest[selected] = event['rest']
        note_midi[selected] = 0 if event['rest'] else event['midi']
        note_phase[selected] = np.clip((times[selected] - event['start']) / event['duration'], 0, 1)
        # 截断延音仍使用源音符的时长和相位，不把截片当成新起音。
        note_duration[selected] = event['duration']
    frame_mask = phone_mask & note_mask
    conflicts = frame_mask & note_rest & (f0 > 0)
    if rest_voicing_policy not in ('mask', 'reject'):
        raise ValueError('休止/有声冲突策略只能为 mask 或 reject')
    if rest_voicing_policy == 'reject' and conflicts.any():
        raise ValueError(f'谱面休止但录音有声的冲突共 {int(conflicts.sum())} 帧；请修正对齐或显式选择 mask 策略')
    if not frame_mask.any():
        raise ValueError('音频/音素/音符没有共同的已知覆盖，不能补造训练目标')
    arrays = {'tokens': tokens, 'token_durations': np.bincount(mel2ph, minlength=len(tokens) + 1)[1:].astype(np.int64),
              'token_mask': np.ones(len(tokens), dtype=bool), 'mel': mel, 'f0': f0, 'voiced': f0 > 0,
              'mel2ph': mel2ph, 'frame_mask': frame_mask, 'audio_frame_mask': np.ones(frames, dtype=bool),
              'phone_mask': phone_mask, 'note_mask': note_mask, 'note_midi': note_midi,
              'note_rest': note_rest, 'note_phase': note_phase, 'phone_phase': phone_phase,
              'note_duration': note_duration, 'speaker_id': np.asarray(tables['speakers'][record['singer']], dtype=np.int64),
              'language_id': np.asarray(tables['languages'][record['language']], dtype=np.int64)}
    validate_feature_arrays(arrays, expected_frames=frames, expected_mels=spec.num_mels)
    metadata = {key: value for key, value in record['metadata'].items() if key not in ('phone_events', 'note_events')}
    metadata.update(phone_events=phone_events, note_events=note_events,
                    source_zero_duration_phone_events=[e for e in record['metadata']['phone_events'] if e['duration'] == 0],
                    source_zero_duration_note_events=[e for e in record['metadata']['note_events'] if e['duration'] == 0],
                    segment={**segment, 'source_uid': record['uid'], 'source_group': record['group'],
                             'source_audio': record['audio'], 'source_num_samples': int(len(waveform)),
                             'sample_rate': spec.sample_rate, 'start_seconds': start, 'end_seconds': end,
                             'num_samples': int(len(samples)), 'num_frames': frames,
                             'unframed_tail_samples': int(len(samples) - frames * spec.hop_size),
                             'sample_coordinates': 'loaded_audio_after_resampling', 'final_segment': final},
                    independent_timelines=True, score_strategy='native_complete_csv',
                    score_consistency={'policy': rest_voicing_policy,
                        'conflict_frames': int(conflicts.sum()),
                        'excluded_frame_indices': np.flatnonzero(conflicts).tolist(),
                        'aligned_frames': int(frame_mask.sum()),
                        'supervised_frames': int((frame_mask & ~conflicts).sum()),
                        'acoustic_supervised_frames': int(frame_mask.sum()),
                        'acoustic_policy': 'all_known_audio_independent_of_pitch_observer',
                        'observed_f0_and_voiced_preserved': True},
                    unknown_tail_policy='keep_audio_and_frames_mask_unknown_alignment',
                    acoustic_acceptance='not_validated', listening_acceptance='not_performed',
                    physiology_acceptance='not_measured')
    item = {key: record[key] for key in ('schema_version', 'dataset', 'singer', 'language', 'audio', 'group')}
    item.update(phones=[event['label'] for event in phones],
                phone_durations=[event['segment_end'] - event['segment_start'] for event in phones],
                note_midi=[event['midi'] for event in notes],
                note_durations=[event['segment_end'] - event['segment_start'] for event in notes],
                num_frames=frames, num_tokens=int(len(tokens)), metadata=metadata)
    return arrays, item


def _existing_build_is_owned(output: Path) -> None:
    """只替换本模块生成的目录；用户添加的其他文件不能跟着旧构建删除。"""
    if not output.exists():
        return
    if not output.is_dir() or output.is_symlink():
        raise ValueError('output_dir 必须为普通目录，不能为文件或符号链接')
    entries = {child.name for child in output.iterdir()}
    if not entries:
        return
    extras = entries - _BUILD_FILES
    # 补充观察与本次基础数据版本绑定。重建时旧观察随旧构建退休，由预处理入口重算。
    if extras:
        from preprocessing.prepare_analysis import is_periodicity_data
        extras = {name for name in extras
                  if not name.endswith('.data') or not is_periodicity_data(output / name)}
    if extras or 'report.json' not in entries:
        raise ValueError('输出目录含非本准备器文件；请使用独立输出目录，禁止覆盖其他工作')
    with (output / 'report.json').open('r', encoding='utf-8-sig') as handle:
        previous = json.load(handle)
    if previous.get('generator') != _GENERATOR:
        raise ValueError('输出目录没有本准备器所有权标记，禁止覆盖')
    container = output / 'features.data'
    if container.exists() and (container.is_symlink() or not container.is_file()):
        raise ValueError('旧 features.data 必须为普通文件')
    feature_dir = output / 'features'
    if feature_dir.exists():
        if not feature_dir.is_dir() or feature_dir.is_symlink():
            raise ValueError('旧 features 目录不是普通目录，禁止清理')
        # Windows 的 DirEntry 缓存枚举时已经取得的属性；不能对 exFAT 同一平铺
        # 目录的数万 Path 重做 is_symlink/is_file，逐次目录查找会拖慢数分钟。
        # 仍逐项拒绝目录、符号链接和所有重解析点，不削弱旧工程所有权校验。
        import stat
        with os.scandir(feature_dir) as children:
            for child in children:
                info = child.stat(follow_symlinks=False)
                if (not stat.S_ISREG(info.st_mode)
                        or getattr(info, 'st_file_attributes', 0)
                        & getattr(stat, 'FILE_ATTRIBUTE_REPARSE_POINT', 0)
                        or len(child.name) != 68 or not child.name.endswith('.npz')
                        or any(c not in '0123456789abcdef' for c in child.name[:-4])):
                    raise ValueError('旧 features 包含非本准备器产物，禁止替换整个目录')


def _remove_build_tree(path: Path, parent: Path) -> None:
    """范围固定在项目内的本次临时/备份构建，不触及原始数据。"""
    if (path.parent != parent or path.resolve().parent != parent.resolve()
            or not path.resolve().is_relative_to(PROJECT_ROOT) or path.is_symlink() or path.is_junction()):
        raise ValueError('拒绝清理未经确认的构建路径')
    shutil.rmtree(path)


def _publish(stage: Path, output: Path, run_id: str, report: dict[str, Any], *, verify=None) -> None:
    backup = output.parent / f'.{output.name}.previous-{run_id}'
    _existing_build_is_owned(output)
    had_previous = output.exists()
    try:
        if had_previous:
            output.rename(backup)
        stage.rename(output)
        # 特征已逐项安全读回；发布后再确认工程入口与运行标识。
        with (output / 'report.json').open('r', encoding='utf-8') as handle:
            published = json.load(handle)
        if published.get('run_id') != run_id or published.get('status') != 'ready':
            raise ValueError('发布后的报告标识不一致')
        if not all((output / name).is_file() for name in _BUILD_FILES - {'features', 'features.data'}):
            raise ValueError('发布后的工程入口不完整')
        if report.get('feature_storage') and not (output / 'features.data').is_file():
            raise ValueError('发布后的集中特征容器缺失')
        if verify is not None:
            # 正式训练检查器按最终相对路径读回；失败则恢复上一套完整构建。
            verify(output)
    except (Exception, KeyboardInterrupt):
        # 中断与普通失败执行同一回滚；仅已移入的新构建能退回 staging。
        # 如果第一步备份改名失败，原 output 仍在，绝不能把它当新构建移走。
        if output.exists() and not stage.exists():
            output.rename(stage)
        if had_previous and backup.exists():
            backup.rename(output)
        raise
    if had_previous:
        try:
            _remove_build_tree(backup, output.parent)
        except OSError as exc:
            # 新工程已确认；旧构建清理失败必须显式报告，不能虚报已清理。
            report['warnings'].append({'kind': 'previous_build_cleanup_failed',
                                       'path': relative_project_path(backup), 'message': str(exc)})
            _write_json(output / 'report.json', report)


def _prepare_record_features(record, *, summary, channel_policy, config, spec, tables,
                             split_groups, stage, output, table_paths, fingerprint,
                             mel_extractor, pitch_extractor, cache, tolerance, feature_writer):
    """完整处理一条录音；独占文件名，保留部分成功与原始失败，不写共享清单。

    同时在途的录音数由 ordered_bounded_map 限制。长录音仍逐切片写入并释放数组，
    不把全库波形或特征积累到 RAM；主线程按原 sorted(uid) 顺序发布元数据。
    """
    from utils.audio import load_audio
    summary = deepcopy(summary)
    warnings, items, issue = [], [], None
    initial_hits, initial_misses = cache.hits, cache.misses
    try:
        audio_digest = _file_digest(project_path(record['audio']))
        waveform = load_audio(project_path(record['audio']), spec, channel_policy=channel_policy)
        if waveform.ndim != 1 or waveform.dtype != np.float32 or not np.isfinite(waveform).all():
            raise ValueError('load_audio 必须返回有限 float32 单声道波形')
        sample_count = int(waveform.size)
        seconds = sample_count / spec.sample_rate
        if seconds < config.data['min_phrase_seconds']:
            warnings.append({'kind':'short_complete_recording_below_slice_minimum',
                'uid':record['uid'],'duration_seconds':seconds,
                'action':'preserve_complete_recording_with_at_least_one_real_frame_no_padding'})
        phone_end = record['metadata']['phone_total_seconds']
        note_end = record['metadata']['note_total_seconds']
        summary.update(num_samples=sample_count, sample_rate=spec.sample_rate, duration_seconds=seconds,
                       audio_minus_phone_seconds=seconds - phone_end,
                       audio_minus_note_seconds=seconds - note_end,
                       unknown_audio_tail_seconds={'phone': max(0.0, seconds - phone_end),
                                                   'note': max(0.0, seconds - note_end)},
                       annotation_beyond_audio_seconds={'phone': max(0.0, phone_end - seconds),
                                                        'note': max(0.0, note_end - seconds)},
                       events_outside_audio={kind: [e for e in record['metadata'][f'{kind}_events'] if e['start'] >= seconds]
                                             for kind in ('phone', 'note')})
        if max(abs(seconds - phone_end), abs(seconds - note_end)) > tolerance:
            if not _nonphonated_annotation_tail(record, seconds):
                raise ValueError('音频与真实标注总时长差超出容差；保留来源时长报告，禁止 min(frames) 裁音频')
            warnings.append({'kind': 'nonphonated_annotation_tail_beyond_audio',
                'uid': record['uid'], 'audio_minus_phone_seconds': seconds - phone_end,
                'audio_minus_note_seconds': seconds - note_end,
                'action': 'preserve_source_events_map_only_existing_audio_no_padding'})
        if 1e-9 < max(abs(seconds - phone_end), abs(seconds - note_end)) <= tolerance:
            warnings.append({'kind': 'audio_annotation_difference_within_tolerance',
                                       'uid': record['uid'], 'audio_minus_phone_seconds': seconds - phone_end,
                                       'audio_minus_note_seconds': seconds - note_end,
                                       'action': 'preserve_all_samples_unknown_tail_masks_zero'})
        ranges = _phrase_ranges(record, sample_count, spec.sample_rate, spec.hop_size,
                                 config.data['min_phrase_seconds'], config.data['max_phrase_seconds'])
        # 先确认真实非空采样覆盖，再以实际帧数校验源标注；不足一帧直接失败，不能补一帧。
        summary['sample_coverage'] = {'coordinates': 'loaded_audio_after_resampling',
                                      'intervals': [[r['start_sample'], r['end_sample']] for r in ranges],
                                      'covered_samples': sum(r['end_sample'] - r['start_sample'] for r in ranges),
                                      'dropped_samples': 0, 'complete': True,
                                      'unframed_tail_samples': sample_count % spec.hop_size}
        subset = split_groups[record['group']]['split']
        summary['split'] = subset
        for index, segment in enumerate(ranges):
            cache_key = {'record': record, 'audio_sha256': audio_digest,
                'segment': segment, 'segment_index': index, 'segments': len(ranges),
                'channel_policy': channel_policy}
            cached = cache.load(cache_key)
            if cached is None:
                arrays, item = _make_features(record, segment, waveform, mel_extractor, pitch_extractor,
                                              spec, tables, final=index == len(ranges) - 1,
                                              rest_voicing_policy=config.data['rest_voicing_policy'])
                cache.save(cache_key, arrays, item)
            else:
                arrays, item = cached
            item['uid'] = f'{record["uid"]}:{index:05d}'
            item['metadata']['segment']['index'] = index
            item['metadata']['segment']['count'] = len(ranges)
            # 共享 HDF5 写入器在内部串行提交，数值计算仍按录音有界并行。
            # 每个条目都完整读回并验证；不再产生每切片 NPZ 或二次 ZIP 压缩。
            from utils.indexed_datasets import FORMAT
            feature_index = hashlib.sha256(item['uid'].encode('utf-8')).hexdigest()
            stored = feature_writer.add(feature_index, arrays, uid=item['uid'])
            checked = feature_writer.read(feature_index, uid=item['uid'], checksum=stored['sha256'])
            validate_feature_arrays(checked, expected_frames=item['num_frames'], expected_mels=spec.num_mels)
            item.update(feature=relative_project_path(output / 'features.data'), split=subset,
                        feature_format=FORMAT, feature_index=stored['index'],
                        feature_sha256=stored['sha256'], feature_bytes=stored['bytes'],
                        tables=table_paths, table_fingerprint=fingerprint, registry_hash=registry_hash(),
                        audio_spec=dict(config.audio))
            items.append(item)

        summary['status'] = 'features_prepared_not_acoustically_accepted'
    except Exception as exc:
        issue = {'phase': 'features', 'dataset': record['dataset'], 'uid': record['uid'],
                 'audio': record['audio'], 'error_type': type(exc).__name__, 'message': str(exc)}
        summary['status'] = 'features_failed'
    return {'record': record, 'summary': summary, 'warnings': warnings, 'items': items,
            'issue': issue, 'cache_hits': cache.hits - initial_hits,
            'cache_misses': cache.misses - initial_misses}


def prepare(config: Config, dataset_config_path: str | Path, output_dir: str | Path,
            dataset_names=None, *, num_workers: int = 1) -> dict[str, Any]:
    """只有显式调用才读取语料/音频；任意来源错误写报告并阻止本次工程发布。"""
    if type(num_workers) is not int or not 1 <= num_workers <= 32:
        raise ValueError('num_workers 必须是 1..32 的整数')
    if Path(output_dir).root:
        raise ValueError('output_dir 必须相对项目根')
    output = project_path(output_dir, output=True)
    if output == PROJECT_ROOT:
        raise ValueError('不能把项目根目录当作 prepared 输出')
    _existing_build_is_owned(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    run_id = uuid4().hex
    lock = output.parent / f'.{output.name}.prepare.lock'
    stage = output.parent / f'.{output.name}.prepare-{run_id}'
    report: dict[str, Any] = {'schema_version': 1, 'generator': _GENERATOR, 'run_id': run_id,
                              'status': 'preparing', 'created_at': datetime.now(timezone.utc).isoformat(),
                              'dataset_config': str(dataset_config_path).replace('\\', '/'),
                              'output_dir': relative_project_path(output), 'sources': [], 'recordings': [],
                              'errors': [], 'warnings': [],
                              'acceptance': {'alignment': 'pending', 'acoustics': 'not_validated',
                                             'listening': 'not_performed', 'physiology': 'not_measured'}}
    # 不抢占或删除其他进程的锁，同一输出目录只能有一个显式准备过程。
    try:
        with lock.open('x', encoding='utf-8') as handle:
            handle.write(run_id)
    except FileExistsError as exc:
        raise RuntimeError(f'输出正在准备中或存在待核查的锁：{relative_project_path(lock)}') from exc
    feature_writer = None
    cache = None
    worker_caches = []
    worker_caches_lock = threading.Lock()
    try:
        stage.mkdir()
        config = config_from_dict(config.to_dict())
        minimum = float(config.data['min_phrase_seconds'])
        maximum = float(config.data['max_phrase_seconds'])
        if not math.isfinite(minimum) or not math.isfinite(maximum) or not 0 < minimum < maximum:
            raise ValueError('本数据层要求 0 < min_phrase_seconds < max_phrase_seconds；默认最长12秒，可显式调整预算')
        tolerance = float(config.data['alignment_tolerance_seconds'])
        if not math.isfinite(tolerance) or tolerance < 0:
            raise ValueError('alignment_tolerance_seconds 必须是有限非负秒数')
        if config.data['missing_score'] != 'reject':
            raise ValueError('只接受原生完整乐谱；不实现 pseudo 音符，missing_score 请配置 reject')
        report.update(config_fingerprint=config_fingerprint(config), audio_spec=dict(config.audio),
                      registry_hash=registry_hash(), data_config=dict(config.data))
        sources = _load_sources(dataset_config_path, dataset_names)
        records: list[dict[str, Any]] = []
        csv_seen: dict[str, list[dict[str, Any]]] = {}
        audio_seen: dict[str, str] = {}
        stats_by_name = {}
        for entry in sources:
            stats = {'name': entry['name'], 'source': entry.get('source', entry['name']),
                     'configuration': entry.get('_configuration', {}), 'test_prefixes': entry.get('test_prefixes', []),
                     'status': 'checking_annotations', 'recordings': 0, 'phrases': 0, 'errors': [], 'selection': {}}
            report['sources'].append(stats)
            stats_by_name[entry['name']] = stats
            # 来源可以显式声明声道处理，未声明的库继续沿用严格全局策略。
            stats['channel_policy'] = entry.get('channel_policy', config.data['channel_policy'])

            def add_issue(issue, stats=stats):
                value = {'phase': 'annotations', **issue}
                report['errors'].append(value)
                stats['errors'].append(value)

            try:
                # 总行数未知，已核查的记录直接计数，禁止为了百分比再扫一次大库。
                with Progress(None, f'标注扫描 [{entry["name"]}]') as scan:
                    csv_path, audio_dir = dataset_paths(entry)
                    stats['csv'] = relative_project_path(csv_path)
                    stats['audio_dir'] = relative_project_path(audio_dir)
                    if csv_path.is_relative_to(output) or audio_dir.is_relative_to(output):
                        raise ValueError('输出目录不能包含输入 CSV 或音频目录')
                    claim_csv_source(csv_seen, entry, csv_path)
                    for record in iter_dataset(entry, on_error=add_issue, selection_report=stats['selection']):
                        summary = {key: record[key] for key in ('uid', 'dataset', 'audio', 'singer', 'language', 'group')}
                        summary.update(source_name=record['metadata']['source_name'],
                                       source_csv=record['metadata']['source_csv'], source_row=record['metadata']['source_row'],
                                       phone_total_seconds=record['metadata']['phone_total_seconds'],
                                       note_total_seconds=record['metadata']['note_total_seconds'],
                                       phone_minus_note_seconds=record['metadata']['phone_minus_note_seconds'],
                                       zero_duration_phone_events=[e for e in record['metadata']['phone_events'] if e['duration'] == 0],
                                       zero_duration_note_events=[e for e in record['metadata']['note_events'] if e['duration'] == 0],
                                       group_resolution=record['metadata']['group_resolution'], status='annotations_checked')
                        report['recordings'].append(summary)
                        record['_report_index'] = len(report['recordings']) - 1
                        stats['recordings'] += 1
                        try:
                            _claim_record_audio(audio_seen, record)
                        except ValueError as error:
                            add_issue({'dataset': entry['name'], 'uid': record['uid'], 'message': str(error)})
                        delta = record['metadata']['phone_minus_note_seconds']
                        if abs(delta) > tolerance:
                            add_issue({'dataset': entry['name'], 'uid': record['uid'],
                                       'message': '独立 phone/note 总时长差超出容差', 'difference_seconds': delta,
                                       'tolerance_seconds': tolerance})
                            summary['status'] = 'alignment_rejected'
                        elif abs(delta) > 1e-9:
                            report['warnings'].append({'kind': 'annotation_totals_differ_within_tolerance',
                                                       'dataset': entry['name'], 'uid': record['uid'],
                                                       'difference_seconds': delta, 'difference_ms': delta * 1000,
                                                       'action': 'keep_independent_timelines_no_audio_crop'})
                        records.append(record)
                        scan.advance(错误=len(stats['errors']))
                    if stats['recordings'] == 0 and not stats['errors']:
                        add_issue({'dataset': entry['name'], 'message': '完整 CSV 没有任何可用记录'})
                    scan.set_postfix(扫描行=stats['selection'].get('scanned_rows', 0),
                                      排除行=stats['selection'].get('excluded_rows', 0), 错误=len(stats['errors']))
                    if stats['errors']:
                        scan.set_description(f'标注扫描失败 [{entry["name"]}]')
                        scan.close('失败')
            except Exception as exc:
                add_issue({'dataset': entry['name'], 'error_type': type(exc).__name__, 'message': str(exc)})
            stats['status'] = 'annotations_failed' if stats['errors'] else 'annotations_checked'
        if report['errors']:
            raise ValueError('来源检查存在错误；本次不发布或默默跳过任何来源')
        split = _split_groups(records, config.training.seed, config.data['validation_fraction'], sources=sources)
        report['split'] = split
        tables = {'vocabulary': {'<pad>': 0},
                  'speakers': {name: index for index, name in enumerate(sorted({r['singer'] for r in records}))},
                  'languages': {name: index for index, name in enumerate(sorted({r['language'] for r in records}))}}
        symbols = sorted({f'{record["language"]}:{phone}' for record in records for phone in record['phones']})
        tables['vocabulary'].update({symbol: index for index, symbol in enumerate(symbols, 1)})
        fingerprint = table_fingerprint(tables)
        report['table_fingerprint'] = fingerprint
        for name, table in tables.items():
            _write_json(stage / f'{name}.json', table)
        table_paths = {name: relative_project_path(output / f'{name}.json') for name in tables}
        # 权重只在全部原生标注检查通过后加载；缺依赖不能偷偷换算法。
        from utils.audio import AudioSpec, MelSpectrogram, load_audio
        from preprocessing.pitch import RMVPEPitch

        spec = AudioSpec(**config.audio)
        with Progress(2, '特征提取器初始化', unit='步') as initialization:
            mel_extractor = MelSpectrogram(spec)
            initialization.advance(阶段='加载 RMVPE')
            pitch_extractor = RMVPEPitch(project_path(config.pitch_checkpoint), device=config.data['pitch_device'])
            initialization.advance()
        # 缓存独立于本次临时工程；失败/中断后保留，只有完整身份相符才可复用。
        # 把代码、权重、设备与表都纳入键，避免修改标签/算法后错用旧特征。
        source_paths = sorted({*PROJECT_ROOT.joinpath('preprocessing').rglob('*.py'),
                               *PROJECT_ROOT.joinpath('modules/pe/rmvpe').rglob('*.py'),
                               PROJECT_ROOT / 'utils/audio.py', PROJECT_ROOT / 'basics/controls.py',
                               PROJECT_ROOT / 'basics/masking.py', PROJECT_ROOT / 'training/data.py'})
        context = {'num_mels': spec.num_mels, 'config': config.to_dict(), 'tables': tables,
                   'registry_hash': registry_hash(),
                   'sources': {relative_project_path(p): _file_digest(p) for p in source_paths},
                   'pitch_checkpoint_sha256': _file_digest(project_path(config.pitch_checkpoint)),
                   'pitch_device': str(getattr(pitch_extractor, 'device', config.data['pitch_device']))}
        cache = FeatureCache(output.parent / '.private' / 'feature_cache', context)
        report['recovery_cache'] = {'context_sha256': cache.context_sha256,
                                  'hits': 0, 'misses': 0,
                                  'root': relative_project_path(cache.root)}
        status_path = output.parent / f'.{output.name}.progress.json'
        def update_status(status, completed):
            value = {'status': status, 'run_id': run_id, 'pid': os.getpid(),
                     'total_recordings': len(records), 'completed_recordings': completed,
                     'phrases': sum(manifest_counts.values()), 'errors': len(report['errors']),
                     'cache_hits': cache.hits, 'cache_misses': cache.misses,
                     'updated_at': datetime.now(timezone.utc).isoformat()}
            temporary_status = status_path.with_suffix('.json.tmp')
            _write_json(temporary_status, value)
            os.replace(temporary_status, status_path)
        serialized_pitch = SerializedPitch(pitch_extractor)
        worker_state = threading.local()
        report['execution'] = {'num_workers': num_workers, 'max_inflight_recordings': num_workers,
                               'pitch_model_instances': 1, 'pitch_extract_serialized': True,
                               'manifest_order': 'sorted_uid'}

        def run_record(record):
            if not hasattr(worker_state, 'cache'):
                worker_state.cache = FeatureCache(cache.root, context)
                with worker_caches_lock:
                    worker_caches.append(worker_state.cache)
                worker_state.mel = MelSpectrogram(spec)
            return _prepare_record_features(record,
                summary=report['recordings'][record['_report_index']],
                channel_policy=stats_by_name[record['dataset']]['channel_policy'],
                config=config, spec=spec, tables=tables, split_groups=split['groups'],
                stage=stage, output=output, table_paths=table_paths, fingerprint=fingerprint,
                mel_extractor=worker_state.mel, pitch_extractor=serialized_pitch,
                cache=worker_state.cache, tolerance=tolerance, feature_writer=feature_writer)

        from utils.indexed_datasets import FORMAT, IndexedFeatureWriter
        feature_writer = IndexedFeatureWriter(stage / 'features.data')
        report['feature_storage'] = {'format': FORMAT, 'path': relative_project_path(output / 'features.data'),
                                     'compression': None, 'arrays_precision': 'unchanged'}
        manifest_counts = {'train': 0, 'valid': 0}
        update_status('preparing_features', 0)
        with (stage / 'train.jsonl').open('w', encoding='utf-8', newline='\n') as train_handle, \
                (stage / 'valid.jsonl').open('w', encoding='utf-8', newline='\n') as valid_handle:
            handles = {'train': train_handle, 'valid': valid_handle}
            # 完整保留原 sorted(uid) 处理顺序；来源切换只更新显示，不重排清单。
            # 各库总录音数取自已完成的标注扫描，累计数也不随来源切换重置。
            completed_by_name = dict.fromkeys(stats_by_name, 0)
            with Progress(len(records), '录音处理', unit='录音') as source_progress, \
                    Progress(None, '音频/Mel/RMVPE/.data', unit='句', position=1) as feature_progress:
                ordered_records = sorted(records, key=lambda value: value['uid'])
                with closing(ordered_bounded_map(run_record, ordered_records, num_workers)) as prepared_results:
                    for result in prepared_results:
                        record, summary = result['record'], result['summary']
                        report['recordings'][record['_report_index']] = summary
                        report['warnings'].extend(result['warnings'])
                        stats = stats_by_name[record['dataset']]
                        name = record['dataset']
                        cache.hits += result['cache_hits']
                        cache.misses += result['cache_misses']
                        source_progress.set_postfix(来源=name, 并发=num_workers,
                            库完成=f'{completed_by_name[name]}/{stats["recordings"]}')
                        feature_progress.set_postfix(阶段='有序提交已校验特征', 来源=name,
                            录音=record['metadata']['source_name'], 并发=num_workers, 缓存命中=cache.hits)
                        for item in result['items']:
                            subset = item['split']
                            handles[subset].write(json.dumps(item, ensure_ascii=False, allow_nan=False, separators=(',', ':')) + '\n')
                            manifest_counts[subset] += 1
                            stats['phrases'] += 1
                            # 写入、读回、清单及覆盖统计全部完成，才算一条真实完成的乐句。
                            feature_progress.advance(阶段='乐句已校验', 帧数=item['num_frames'])

                        if result['issue'] is None:
                            stats['status'] = 'features_failed' if stats['errors'] else 'features_prepared'
                            completed_by_name[name] += 1
                            source_progress.advance(库完成=f'{completed_by_name[name]}/{stats["recordings"]}',
                                                    库乐句=stats['phrases'], 库错误=len(stats['errors']))
                            if source_progress.n % 25 == 0:
                                update_status('preparing_features', source_progress.n)
                        else:
                            issue = result['issue']
                            report['errors'].append(issue)
                            stats['errors'].append(issue)
                            stats['status'] = 'features_failed'
                            source_progress.set_postfix(库错误=len(stats['errors']))
                            feature_progress.set_postfix(阶段='录音处理失败', 错误=len(stats['errors']))
                            if len(stats['errors']) <= 3:
                                write_message(f'[特征失败] {record["uid"]}: {issue["error_type"]}: {issue["message"]}')
                            update_status('preparing_features_with_errors', source_progress.n)
                    # 保持逐项收集错误的原行为；失败录音不推进，末行明确表示本轮失败。
                if report['errors']:
                    source_progress.set_description('录音处理失败')
                    feature_progress.set_description('音频/Mel/RMVPE/.data 失败')
                    source_progress.close('失败')
                    feature_progress.close('失败')
                report['recovery_cache'].update(hits=cache.hits, misses=cache.misses)
                update_status('failed' if report['errors'] else 'features_complete', source_progress.n)
        if report['errors']:
            raise ValueError('特征准备存在错误；新工程不会发布，错误样本没有被默默排除后继续训练')
        if not all(manifest_counts.values()):
            raise ValueError('train/valid 乐句必须均非空，不能以空验证集冒充完成')
        feature_writer.finalize()
        report.update(status='ready', manifest_counts=manifest_counts,
                      finished_at=datetime.now(timezone.utc).isoformat())
        report['acceptance']['alignment'] = 'native_timelines_checked_with_explicit_tolerance'
        report['warnings'].append({'kind': 'group_identity_audit_required',
                                   'message': '稳定分组不等于已证明跨来源同歌已全部识别；未核验 group 不能证明新歌曲泛化'})
        # 发布只计已完成的实际操作；原子替换、入口校验及回滚仍由原发布器负责。
        with Progress(2, '数据发布', unit='步') as publication:
            _write_json(stage / 'report.json', report)
            publication.advance(阶段='原子发布与入口校验')
            _publish(stage, output, run_id, report)
            publication.advance(阶段='已发布')
        update_status('ready', len(records))
        return report
    except (Exception, KeyboardInterrupt) as exc:
        report['status'] = 'interrupted' if isinstance(exc, KeyboardInterrupt) else 'failed'
        report['finished_at'] = datetime.now(timezone.utc).isoformat()
        if not report['errors']:
            report['errors'].append({'phase': 'prepare', 'error_type': type(exc).__name__, 'message': str(exc)})
        report['failure'] = {'error_type': type(exc).__name__, 'message': str(exc),
                              'previous_build_preserved': output.exists()}
        failed_output = output if not output.exists() else output.parent / f'{output.name}.failed-{run_id}'
        failed_output.mkdir(parents=True, exist_ok=False)
        failure_report = failed_output / 'report.json'
        _write_json(failure_report, report)
        if isinstance(exc, KeyboardInterrupt):
            # 保留原中断类型，让 CLI 使用约定的 130 退出码，同时落盘诊断并释放本次锁。
            raise
        raise PreparationError('数据准备失败', relative_project_path(failure_report)) from exc
    finally:
        # ordered_bounded_map 已在返回前 join 全部线程；此时才能关闭共享 HDF5 文件。
        if feature_writer is not None:
            feature_writer.close()
        # 只释放本轮持有的引用；不能关闭同进程内其他输出目录正在使用的缓存。
        for worker_cache in worker_caches:
            worker_cache.close()
        if cache is not None:
            cache.close()
        try:
            if stage.exists():
                _remove_build_tree(stage, output.parent)
        finally:
            try:
                if lock.read_text(encoding='utf-8') == run_id:
                    lock.unlink()
            except FileNotFoundError:
                pass
