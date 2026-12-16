"""Flash 的有界并行二值化。主进程独占真实模型和索引，子进程只做 CPU 计算。

不改变时轴、声道、权重、切片或输出字段。一个批次的两份 data 先落盘，
独立读回并验证，最后提交 SQLite。中断时沿用原缓存的尾部恢复机制。
"""
from __future__ import annotations

from collections import deque
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from contextlib import closing, ExitStack
from hashlib import sha256
import multiprocessing
import os

import numpy as np

from preprocessing import v3_cache as core
from preprocessing.v3_contract import V3Analyzer, input_path, sha256_file
from preprocessing.dataset_registry import validate_sample_identity
from preprocessing.oral_projection import OralProjectionConfig
from preprocessing.v3_features import extract_features


class _MeasuredTracks:
    """传递 VR 在同一条波形上实算的双轨；CPU 进程中不再重复加载模型。"""

    def __init__(self, tracks):
        self.tracks = tracks

    def separate(self, waveform, sample_rate):
        harmonic, aperiodic = self.tracks
        if sample_rate != 44100 or not np.array_equal(waveform - harmonic, aperiodic):
            raise ValueError('VR 双轨与当前原音不匹配')
        return self.tracks


def _finish(wave, sr, hop, source_rate, alignment, hints, settings, options, contract,
            observed, tracks, pitch, tables):
    """CPU 进程池只接收当前样本的实算数组，不打开 GPU 或缓存写句柄。"""
    f0, voiced = pitch
    measured = {'f0_hz': f0, 'voiced': voiced, 'valid_frames': np.ones(len(f0), bool),
                'frame_times_s': np.arange(len(f0), dtype=np.float64) * hop / sr}
    arrays = extract_features(wave, sr, **observed, contract=contract, rmvpe=measured,
        source_sample_rate=source_rate, vr_separator=_MeasuredTracks(tracks),
        minimum_rms_dbfs=settings['minimum_rms_dbfs'],
        oral_config=OralProjectionConfig(min_quality=settings['min_observation_quality']),
        hop_size=hop, alignment=alignment, **hints, **options)
    summary = core.validate_feature_arrays(arrays)
    core._validate_table_ids(arrays, tables)
    return summary, core._pack_blocks(arrays)


def _verify(root, entry, tables, coverage):
    """从实际数据文件逐块验证 SHA、结构和三表；只返回小型统计，不传回波形。"""
    arrays = core._load_payload(root, entry)
    core._validate_table_ids(arrays, tables)
    if coverage:
        report = core._coverage_start()
        core._coverage_add(report, arrays)
        return report


def _bounded_map(pool, func, items, capacity):
    """限制在途任务数，按原始 UID 顺序收取结果，异常直接向上抛。"""
    queue = deque()
    for args in items:
        queue.append(pool.submit(func, *args))
        if len(queue) >= capacity:
            yield queue.popleft().result()
    while queue:
        yield queue.popleft().result()


def coverage_for_entries(cache, document, workers):
    # 保持原封口的 UID 顺序和浮点累加顺序，线程数不影响统计结果。
    result = core._coverage_start()
    def requests():
        for entry in document['items'].values():
            validate_sample_identity(entry, dataset_stage=cache.dataset_stage)
            yield cache.root, entry, cache.tables, True

    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context('spawn')) as pool:
        for part in _bounded_map(pool, _verify, requests(), 3 * workers):
            for key in ('samples', 'total_frames', 'aligned_frames'):
                result[key] += part[key]
            for field in ('physical', 'oral_polarity'):
                for axis, values in part[field].items():
                    for key, value in values.items():
                        result[field][axis][key] += value
    return core._coverage_finish(result)


def _append(cache, batch, pool, count):
    """新建/续跑只追加新 UID，不替换已提交的块。整批共享一次绑定检查。"""
    with cache.lock, closing(cache._db()) as db, ExitStack() as stack:
        cache._check_db(db)
        cache._recover_tails(db)
        handles = {role: stack.enter_context(path.open('ab')) for role, path in cache.data_paths.items()}
        entries = []
        for identity, (summary, buffers) in batch:
            uid = identity['uid']
            validate_sample_identity(identity, dataset_stage=cache.dataset_stage)
            if db.execute('SELECT 1 FROM items WHERE uid=?', (uid,)).fetchone():
                raise ValueError('并行追加期间 UID 已被其他写入器提交：' + uid)
            parts = {}
            for role, handle in handles.items():
                data = buffers[role]
                parts[role] = {'file': role + '.data', 'offset': handle.tell(),
                    'size_bytes': len(data), 'sha256': sha256(data).hexdigest()}
                handle.write(data)
            entry = {**identity, **summary, 'payloads': parts, 'sha256': core._payload_identity(parts)}
            entries.append(entry)
        for handle in handles.values():
            handle.flush()
            os.fsync(handle.fileno())
        # 验证的是实际写入的数据。任一子任务失败，不提交任何一条索引。
        checks = [pool.submit(_verify, cache.root, entry, cache.tables, False) for entry in entries]
        for check in checks:
            check.result()
        with db:
            for entry in entries:
                cache._store_entry(db, entry)
            cache._set(db, 'committed_ends', {role: h.tell() for role, h in handles.items()})
        # 每批均可从 SQLite 恢复。大库按几何间隔生成中间快照，避免重复序列化全库。
        end = count + len(entries)
        if not count or count.bit_length() != end.bit_length():
            cache._commit_manifest(cache._current())

def _same_input(entry, identity):
    return all(entry.get(k) == identity[k] for k in (
        'uid', 'input_sha256', 'item_input_sha256', 'feature_input_sha256', 'split',
        'dataset_name', 'label_mode', 'quality_tier', 'stages'))


def _parent_for(cache):
    """精调只复用已封口父缓存中生产器、三表、输入和许可完全相同的条目。"""
    if cache.dataset_stage != 'finetune':
        return None
    parent = (cache.binding.get('registry') or {}).get('parent_tables')
    if not parent or not parent.get('manifest'):
        return None
    path = input_path(parent['manifest'])
    if sha256_file(path) != parent['manifest_sha256']:
        raise ValueError('预训练清单在读取三表后发生变化')
    doc = core.load_manifest(parent['manifest'], verify=False)
    if (not doc.get('complete') or doc['dataset_stage'] != 'pretrain'
            or doc['binding_sha256'] != parent['binding_sha256']
            or sha256_file(path) != parent['manifest_sha256']):
        raise ValueError('精调父缓存必须是同一份已封口的预训练清单')
    if (doc['core_producer_sha256'] != cache.core_producer_sha256
            or doc['tables'] != cache.tables
            or doc['binding'].get('rmvpe_inference') != cache.binding.get('rmvpe_inference')):
        return None
    core._verify_storage(path.parent, doc, verify_sha=False)
    return path.parent, doc['items']


def _read_parent(root, entry):
    # 每块均与预训练摘要比对；写到精调目录后再按精调三表反序列化验签。
    validate_sample_identity(entry, dataset_stage='finetune')
    if core._payload_identity(entry['payloads']) != entry['sha256']:
        raise ValueError('预训练样本双块摘要不符')
    buffers = {}
    for role in ('features', 'analysis'):
        part = entry['payloads'][role]
        with core._part_path(root, part, role).open('rb') as handle:
            handle.seek(part['offset'])
            data = handle.read(part['size_bytes'])
        if len(data) != part['size_bytes'] or sha256(data).hexdigest() != part['sha256']:
            raise ValueError('父缓存数据损坏：' + entry['uid'])
        buffers[role] = data
    return {key: entry[key] for key in ('num_frames', 'num_tokens', 'speaker_id', 'language_id',
                                       'num_mels', 'array_schema_sha256')}, buffers

def _read_input(record, cache, settings, previous, parent):
    """按当前阶段重算每条输入身份；既有 UID 绝不因只同名就复用。"""
    feature_settings = cache.binding['settings']
    (item, data, info, policy, conversion, source, alignment, provenance,
     metadata, split, feature_hash, digest) = core._prepare_input(
        record, cache.dataset_stage, settings, feature_settings)
    uid = record['uid']
    if split not in ('train', 'valid', 'test') or '\0' in uid:
        raise ValueError('缓存 UID 或数据划分无效：' + uid)
    identity = {'uid': uid, 'input_sha256': digest, 'item_input_sha256': digest,
                'feature_input_sha256': feature_hash, 'split': split, **metadata,
                'source_record': source, 'provenance': provenance}
    for key in ('prev_uid', 'source_audio', 'source_start_s', 'source_end_s'):
        identity[key] = source.get(key)
    if uid in previous:
        if not _same_input(previous[uid], identity):
            raise ValueError('已有样本输入发生变化，请显式增量更新：' + uid)
        return identity, 'resume', None
    if parent is not None:
        root, entries = parent
        entry = entries.get(uid)
        if entry is not None and _same_input(entry, identity):
            return identity, 'parent', _read_parent(root, entry)
    wave, rate = core._decode_record(record, data, info, policy, conversion, feature_settings['sample_rate'])
    hints = {k: record.get(k) for k in ('note_onsets_s', 'vowel_onsets_s', 'source_bandlimit_hz')}
    return identity, 'new', (wave, rate, alignment, hints, item)


def cuda_models(binding, settings, cpu_threads, sr, hop):
    """显式 CUDA 且仅限原版 PT。记录实际使用的推理环境，防止设备意外改变后续写。"""
    from preprocessing.rmvpe import RMVPEExtractor, DEFAULT_PT
    from preprocessing.vr_separator import VRSeparator
    if binding['models']['rmvpe']['model'] != DEFAULT_PT or settings['vr_device'] == 'cpu':
        raise ValueError('CUDA 并行仅接受 PT 基频及 auto/cuda VR，不能覆盖指定 CPU 或 ONNX')
    pitch = RMVPEExtractor(device='cuda', cpu_threads=cpu_threads)
    core._validate_rmvpe_extractor(pitch, binding['models']['rmvpe'])
    analyzer = V3Analyzer(cpu_threads=cpu_threads, device='cuda')
    for role in ('analyzer', 'pitch'):
        if analyzer.binding[role] != binding['models'][role]:
            raise ValueError('实际分析器与绑定不同：' + role)
    vr = VRSeparator(settings['vr_checkpoint'], device='cuda')
    if vr.binding != binding['models']['vr']:
        raise ValueError('实际 VR 分离器与绑定不同')
    binding['rmvpe_inference'] = pitch.binding_for(hop, sr)
    binding['settings']['cuda_inference'] = {
        'providers': analyzer.binding['providers'], 'onnxruntime': analyzer.binding['runtime'],
        'use_tf32': False, 'rmvpe_device': 'cuda', 'vr_device': 'cuda'}
    return pitch, analyzer, vr


def run_parallel(cache, records, settings, models, workers, progress):
    """有界解码、三路独立模型推理、CPU 信号处理及单写者按序提交。"""
    pitch, analyzer, vr = models
    feature_settings = cache.binding['settings']
    sr, hop = feature_settings['sample_rate'], feature_settings['hop_size']
    previous = cache._current()['items']
    parent = _parent_for(cache)
    generated = reused = copied = 0
    capacity = max(8, 2 * workers)
    batch_size = min(16, capacity)
    with ExitStack() as stack:
        pool = stack.enter_context(ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context('spawn')))
        readers = stack.enter_context(ThreadPoolExecutor(min(workers, 4)))
        # 同一个模型只由单个线程调用；不同模型可重叠，无需重复分配模型权重。
        f0_queue, obs_queue, vr_queue = [stack.enter_context(ThreadPoolExecutor(1)) for _ in range(3)]
        def infer(args):
            wave, rate, alignment, hints, item = args
            if item['vr_device'] == 'cpu':
                raise ValueError('来源显式要求 CPU VR，不得使用 CUDA 并行')
            # 特长完整标注可达两分钟。单独依次跑三个真实模型，释放空闲显存后
            # 再跑原长 VR，不拆句、更不截断。普通歌切仍按三条独立队列处理。
            if len(wave) > 36 * sr:
                import torch
                measured = f0_queue.submit(pitch.extract, wave, sr, len(wave) // hop, hop, sr).result()
                observed = obs_queue.submit(analyzer.observe, wave, sr).result()
                torch.cuda.empty_cache()
                tracks = vr_queue.submit(vr.separate, wave, sr).result()
                torch.cuda.empty_cache()
                return pool.submit(_finish, wave, sr, hop, rate, alignment, hints, item,
                    feature_settings['feature_options'], analyzer.contract, observed, tracks,
                    measured, cache.tables)
            f0 = f0_queue.submit(pitch.extract, wave, sr, len(wave) // hop, hop, sr)
            obs = obs_queue.submit(analyzer.observe, wave, sr)
            tracks = vr_queue.submit(vr.separate, wave, sr)
            return pool.submit(_finish, wave, sr, hop, rate, alignment, hints, item,
                feature_settings['feature_options'], analyzer.contract, obs.result(),
                tracks.result(), f0.result(), cache.tables)

        def jobs():
            items = ((rec, cache, settings, previous, parent) for rec in records)
            for identity, mode, value in _bounded_map(readers, _read_input, items, capacity):
                if mode == 'new':
                    value = infer(value)
                yield identity, mode, value

        # 在单独的调度线程内填充 GPU / CPU 队列；主线程阻塞于 fsync 时可继续推理。
        scheduler = stack.enter_context(ThreadPoolExecutor(1))
        source = jobs()
        pending = deque(scheduler.submit(next, source, None) for _ in range(min(capacity, len(records))))
        batch = []
        written = len(previous)
        for number in range(1, len(records) + 1):
            identity, mode, value = pending.popleft().result()
            if number + capacity <= len(records):
                pending.append(scheduler.submit(next, source, None))
            if mode == 'resume':
                reused += 1
            else:
                if mode == 'new':
                    value = value.result()
                    generated += 1
                else:
                    copied += 1
                batch.append((identity, value))
            if len(batch) >= batch_size or number == len(records) or (not batch and number % 512 == 0):
                if batch:
                    _append(cache, batch, pool, written)
                    written += len(batch)
                    batch.clear()
                if progress is not None:
                    progress({'uid': identity['uid'], 'generated': generated, 'reused': reused,
                              'copied': copied, 'processed': number, 'total': len(records)})
    return generated, reused, copied
