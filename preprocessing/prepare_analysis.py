"""为已发布的二值化数据补充周期性与构音观察，提交一个可恢复的 analysis.data。"""
from __future__ import annotations

from contextlib import closing, contextmanager
from dataclasses import asdict, dataclass, field
from functools import partial
import hashlib
import json
import math
import os
from pathlib import Path
import sqlite3
import stat

from filelock import FileLock
import numpy as np
import soundfile as sf

from basics.config import PROJECT_ROOT, Config, project_path
from preprocessing.parallel import ordered_bounded_map
from preprocessing import articulation_store
from preprocessing.periodicity import (ACOUSTIC_INDICES, ACOUSTIC_NAMES, ARTICULATORY_START,
                                        BANDS_HZ, MASK_NAMES, SAMPLE_RATE, SCHEMA, SCORE_NAMES,
                                        PeriodicityAnalyzer, align_acoustic, align_articulation,
                                        align_periodicity, file_sha256, signal_support)
from utils.audio import resample_audio
from utils.indexed_datasets import IndexedFeatureReader, feature_digest
from utils.progress import Progress
from utils.shared_features import base_feature_identity


_APPLICATION_ID = 0x43535032
_BASE_FILES = ('features.data', 'report.json', 'train.jsonl', 'valid.jsonl',
               'vocabulary.json', 'languages.json', 'speakers.json')


@dataclass(frozen=True)
class Phrase:
    uid: str
    feature_sha: str
    start: int
    end: int
    frames: int
    index: int
    count: int


@dataclass
class Recording:
    uid: str
    audio: str
    split: str
    samples: int
    channel_policy: str
    phrases: list[Phrase] = field(default_factory=list)


def _identity(path: Path) -> tuple[int, ...]:
    info = path.lstat()
    if (not stat.S_ISREG(info.st_mode)
            or getattr(info, 'st_file_attributes', 0) & getattr(stat, 'FILE_ATTRIBUTE_REPARSE_POINT', 0)):
        raise ValueError(f'分析数据要求普通文件：{path}')
    return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)


def _json(value) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False)


def _meta(db: sqlite3.Connection, key: str):
    row = db.execute('SELECT value FROM metadata WHERE key = ?', (key,)).fetchone()
    return None if row is None else json.loads(row[0])


def _set_meta(db: sqlite3.Connection, key: str, value) -> None:
    db.execute('INSERT OR REPLACE INTO metadata VALUES (?, ?)', (key, _json(value)))


def _db(path: Path, *, readonly: bool = False) -> sqlite3.Connection:
    if path.exists() or path.is_symlink():
        _identity(path)
    db = sqlite3.connect(path.as_uri() + ('?mode=ro' if readonly else '?mode=rwc'), uri=True)
    db.execute('PRAGMA foreign_keys=ON')
    db.execute('PRAGMA trusted_schema=OFF')
    return db


def is_periodicity_data(path: Path) -> bool:
    """仅识别本模块已封口的普通文件，供基础工程替换时判断文件归属。"""
    try:
        with closing(_db(path, readonly=True)) as db:
            return (db.execute('PRAGMA application_id').fetchone() == (_APPLICATION_ID,)
                    and _meta(db, 'schema') == SCHEMA and _meta(db, 'completion') is not None)
    except (OSError, ValueError, sqlite3.Error):
        return False


def _initialise(db: sqlite3.Connection, binding: dict) -> None:
    marker = db.execute('PRAGMA application_id').fetchone()[0]
    if marker == _APPLICATION_ID:
        if _meta(db, 'schema') != SCHEMA or _meta(db, 'binding') != binding:
            raise ValueError('已有续跑文件的分析协议或输入绑定不同')
        return
    # 文件事务保证整条录音的所有乐句一起提交。SQLite 回滚日志由数据库负责恢复。
    if marker != 0 or db.execute("SELECT name FROM sqlite_schema WHERE type = 'table'").fetchone():
        raise ValueError('分析暂存路径已由其他文件占用')
    with db:
        db.execute('BEGIN')
        db.execute(f'PRAGMA application_id={_APPLICATION_ID}')
        db.execute('CREATE TABLE metadata(key TEXT PRIMARY KEY, value TEXT NOT NULL) WITHOUT ROWID')
        db.execute('''CREATE TABLE recordings(
            uid TEXT PRIMARY KEY, source_signature TEXT NOT NULL, source_sha TEXT NOT NULL,
            source_rate INTEGER NOT NULL, source_channels INTEGER NOT NULL, source_samples INTEGER NOT NULL
            ) WITHOUT ROWID''')
        db.execute('''CREATE TABLE phrases(
            uid TEXT PRIMARY KEY, source_uid TEXT NOT NULL REFERENCES recordings(uid) ON DELETE CASCADE,
            feature_sha TEXT NOT NULL, frames INTEGER NOT NULL, scores BLOB NOT NULL, masks BLOB NOT NULL,
            acoustic BLOB NOT NULL, acoustic_quality BLOB NOT NULL, acoustic_valid BLOB NOT NULL,
            checksum TEXT NOT NULL) WITHOUT ROWID''')
        db.execute('CREATE INDEX phrases_recording ON phrases(source_uid)')
        _set_meta(db, 'schema', SCHEMA)
        _set_meta(db, 'binding', binding)


def _base_snapshot(base: Path) -> tuple[dict, dict]:
    with Progress(len(_BASE_FILES), '绑定已发布二值化数据', unit='文件') as progress:
        states = {name: _identity(base / name) for name in _BASE_FILES}
        digests = {}
        for name in _BASE_FILES:
            progress.set_postfix(文件=name)
            digests[name] = (base_feature_identity(base / name) if name == 'features.data' else
                             {'sha256': file_sha256(base / name), 'bytes': states[name][2]})
            progress.advance()
    _check_snapshot(base, states)
    return digests, states


def _check_snapshot(base: Path, states: dict) -> None:
    if any(_identity(base / name) != expected for name, expected in states.items()):
        raise ValueError('现有二值化数据在分析期间改变，停止发布')


def _load_recordings(base: Path, config: Config) -> tuple[dict[str, Recording], dict[str, str]]:
    rate, hop = config.audio['sample_rate'], config.audio['hop_size']
    report = json.loads((base / 'report.json').read_text(encoding='utf-8-sig'))
    original_container = (base / 'features.data').relative_to(PROJECT_ROOT).as_posix()
    if (report['status'] != 'ready' or report['audio_spec'] != config.audio
            or report['feature_storage']['path'] != original_container):
        raise ValueError('附加分析须使用与当前配置和路径一致的已发布集中二值化数据')
    policies = {source['name']: source['channel_policy'] for source in report['sources']}
    records: dict[str, Recording] = {}
    for item in report['recordings']:
        uid = item['uid']
        policy = policies[item['dataset']]
        if uid in records or item['sample_rate'] != rate or policy not in ('reject', 'mean'):
            raise ValueError(f'源录音身份、时基或声道规则有冲突：{uid}')
        records[uid] = Recording(uid, item['audio'], item['split'], item['num_samples'], policy)
    phrase_splits: dict[str, str] = {}
    with Progress(sum(report['manifest_counts'].values()), '读取原乐句时序', unit='句') as progress:
        for split in ('train', 'valid'):
            count = 0
            with (base / f'{split}.jsonl').open(encoding='utf-8-sig') as manifest:
                for text in manifest:
                    row = json.loads(text)
                    uid = row['uid']
                    segment = row['metadata']['segment']
                    recording = records[segment['source_uid']]
                    start, end, frames = segment['start_sample'], segment['end_sample'], row['num_frames']
                    feature_sha = row['feature_sha256']
                    if (uid in phrase_splits or row['split'] != split or recording.split != split
                            or row['feature'] != original_container or row['audio_spec'] != config.audio
                            or row['audio'] != recording.audio or segment['source_audio'] != recording.audio
                            or segment['source_num_samples'] != recording.samples or segment['sample_rate'] != rate
                            or segment['sample_coordinates'] != 'loaded_audio_after_resampling'
                            or not 0 <= start < end <= recording.samples or start % hop
                            or (end - start) // hop != frames or frames != segment['num_frames'] or frames < 1
                            or len(feature_sha) != 64 or any(c not in '0123456789abcdef' for c in feature_sha)):
                        raise ValueError(f'原乐句的身份、时间轴或基础特征不符：{uid}')
                    recording.phrases.append(Phrase(uid, feature_sha, start, end, frames,
                                                     segment['index'], segment['count']))
                    phrase_splits[uid] = split
                    count += 1
                    progress.advance(划分=split)
            if count != report['manifest_counts'][split]:
                raise ValueError(f'乐句数与原二值化报告不符：{split}')
    for recording in records.values():
        phrases = recording.phrases
        phrases.sort(key=lambda phrase: phrase.index)
        end = 0
        for index, phrase in enumerate(phrases):
            if phrase.index != index or phrase.count != len(phrases) or phrase.start != end:
                raise ValueError(f'原乐句未连续覆盖同一录音：{recording.uid}')
            end = phrase.end
        if not phrases or end != recording.samples:
            raise ValueError(f'原乐句覆盖缺失：{recording.uid}')
    return records, phrase_splits


def _observe(recording: Recording, *, analyzer: PeriodicityAnalyzer, config: Config,
             preserve_periodicity: bool):
    path = project_path(recording.audio)
    signature = _identity(path)
    # 同一个已打开文件先取字节摘要、再从头解码，绑定实际送入 ONNX 的录音版本。
    with path.open('rb') as handle:
        digest = hashlib.file_digest(handle, 'sha256').hexdigest()
        handle.seek(0)
        waveform, rate = sf.read(handle, dtype='float32', always_2d=True)
    if _identity(path) != signature:
        raise ValueError(f'录音在读取期间改变：{recording.audio}')
    count, channels = waveform.shape
    target_rate, hop = config.audio['sample_rate'], config.audio['hop_size']
    if (count < 1 or rate < 1 or (count * target_rate + rate - 1) // rate != recording.samples
            or channels != 1 and recording.channel_policy != 'mean'):
        raise ValueError(f'原录音长度或声道不符合已发布二值化：{recording.audio}')
    mono = waveform[:, 0] if channels == 1 else waveform.mean(axis=1, dtype=np.float64).astype(np.float32)
    analysis_waveform = resample_audio(mono, rate, SAMPLE_RATE)
    obs, quality, main_valid, periodicity = analyzer.observe(
        analysis_waveform, include_periodicity=not preserve_periodicity)
    centers = np.concatenate([part.start + np.arange(part.frames, dtype=np.int64) * hop
                              for part in recording.phrases])
    aligned = {}
    if periodicity is None:
        present = signal_support(analysis_waveform, centers, sample_rate=target_rate,
                                 minimum_rms_dbfs=config.analysis.minimum_rms_dbfs)
    else:
        raw, valid = periodicity
        aligned = align_periodicity(raw, valid, analysis_waveform, centers, sample_rate=target_rate,
                                    minimum_rms_dbfs=config.analysis.minimum_rms_dbfs,
                                    threshold=config.analysis.periodicity_threshold)
        present = aligned['masks'][:, 2]
        aligned.update(align_acoustic(obs[:, ACOUSTIC_INDICES], quality[:, ACOUSTIC_INDICES], main_valid,
                                      centers, sample_rate=target_rate, source_rate=rate,
                                      signal_present=present, periodic=aligned['masks'][:, 4]))
    articulation = align_articulation(obs[:, ARTICULATORY_START:], quality[:, ARTICULATORY_START:],
                                      main_valid, centers, sample_rate=target_rate, signal_present=present)
    rows, extra_rows, offset = [], [], 0
    for part in recording.phrases:
        end = offset + part.frames
        if aligned:
            section = {name: values[offset:end] for name, values in aligned.items()}
            section['scores'] = section['scores'].astype('<f4', copy=False)
            rows.append((part.uid, recording.uid, part.feature_sha, part.frames,
                         *(section[name].tobytes() for name in _ARRAY_FIELDS), feature_digest(section)))
        section = {name: values[offset:end] for name, values in articulation.items()}
        extra_rows.append((part.uid, *articulation_store.encode(section)))
        offset = end
    return (recording.uid, _json(signature), digest, rate, channels, count), rows, extra_rows


_ARRAY_FIELDS = {'scores': ('<f4', len(SCORE_NAMES)), 'masks': ('?', len(MASK_NAMES)),
                 'acoustic': ('<f4', len(ACOUSTIC_NAMES)), 'acoustic_quality': ('<f4', len(ACOUSTIC_NAMES)),
                 'acoustic_valid': ('?', len(ACOUSTIC_NAMES))}
_ARRAY_SQL = ', '.join(_ARRAY_FIELDS)


def _decode(row, phrase_uid: str) -> dict[str, np.ndarray]:
    frames, *blobs, checksum = row
    result = {}
    for (name, (dtype, width)), blob in zip(_ARRAY_FIELDS.items(), blobs, strict=True):
        if dtype == '?' and np.any(np.frombuffer(blob, dtype=np.uint8) > 1):
            raise ValueError(f'分析掩码有非法字节：{phrase_uid}')
        result[name] = np.frombuffer(blob, dtype=dtype).reshape(frames, width)
    if feature_digest(result) != checksum:
        raise ValueError(f'分析特征摘要不一致：{phrase_uid}')
    return result

class PeriodicityReader:
    """按原乐句身份和特征 SHA 读取观察；掩码未知时由调用方保留未知。"""

    def __init__(self, path: Path):
        self.db = _db(path.resolve(), readonly=True)
        try:
            if self.db.execute('PRAGMA application_id').fetchone() != (_APPLICATION_ID,) or _meta(self.db, 'schema') != SCHEMA:
                raise ValueError('不是本版本的周期性分析容器')
            self.completion = _meta(self.db, 'completion')
            if self.completion is None:
                raise ValueError('周期性分析容器尚未封口')
            self.articulation = _meta(self.db, 'articulation_completion')
        except BaseException:
            self.close()
            raise

    def read(self, record: dict, *, articulation: bool = False) -> dict[str, np.ndarray]:
        row = self.db.execute(f'''SELECT frames, {_ARRAY_SQL}, checksum FROM phrases
                                 WHERE uid=? AND feature_sha=? AND frames=? AND source_uid=?''', (
            record['uid'], record['feature_sha256'], record['num_frames'],
            record['metadata']['segment']['source_uid'])).fetchone()
        if row is None:
            raise ValueError(f'原乐句或特征版本与附加分析不符：{record["uid"]}')
        uid = record['uid']
        result = _decode(row, uid)
        if articulation:
            if self.articulation is None:
                raise ValueError('缺少已封口构音观察，请先执行 --append-analysis')
            extra = self.db.execute('SELECT payload, checksum FROM articulation WHERE uid=?', (uid,)).fetchone()
            if extra is None:
                raise ValueError(f'缺少对应乐句的构音观察：{uid}')
            result.update(articulation_store.decode(row[0], *extra, uid))
        return result

    def close(self) -> None:
        self.db.close()


def _audit(db: sqlite3.Connection, recordings: dict[str, Recording], splits: dict[str, str]) -> dict:
    """逐乐句读回及摘要校验，同时计量两图在可听、有双路支撑帧上的分歧。"""
    if db.execute('PRAGMA quick_check').fetchall() != [('ok',)]:
        raise ValueError('周期性 .data 容器未通过 SQLite 完整性检查')
    expected = {p.uid: (r.uid, p.feature_sha, p.frames) for r in recordings.values() for p in r.phrases}
    sources = dict(db.execute('SELECT uid, source_signature FROM recordings'))
    if sources.keys() != recordings.keys():
        raise ValueError('分析容器未覆盖全部录音')
    for uid, recording in recordings.items():
        if _json(_identity(project_path(recording.audio))) != sources[uid]:
            raise ValueError(f'录音在分析后改变：{recording.audio}')
    digest = hashlib.sha256()
    counts = {'train': 0, 'valid': 0}
    total = audible = paired = periodic = nonperiodic = 0
    sums = np.zeros(6, dtype=np.float64)
    acoustic_counts = np.zeros(len(ACOUSTIC_NAMES), dtype=np.int64)
    fields = f'uid, source_uid, feature_sha, frames, {_ARRAY_SQL}, checksum'
    with Progress(len(splits), '读回校验周期性观察', unit='句') as progress:
        for uid, source, base_sha, frames, *blobs, checksum in db.execute(f'SELECT {fields} FROM phrases ORDER BY uid'):
            if expected.pop(uid, None) != (source, base_sha, frames):
                raise ValueError(f'周期性观察的乐句身份或时间轴不符：{uid}')
            arrays = _decode((frames, *blobs, checksum), uid)
            acoustic_counts += arrays['acoustic_valid'].sum(axis=0)
            main, pitch, signal, known, high = arrays['masks'].T
            v = main & pitch & signal
            x, y = arrays['scores'][v, :2].astype(np.float64).T
            sums += [x.sum(), y.sum(), x @ x, y @ y, x @ y, np.abs(x - y).sum()]
            total += frames
            audible += int(signal.sum())
            paired += len(x)
            periodic += int(high.sum())
            nonperiodic += int((known & ~high).sum())
            counts[splits[uid]] += 1
            digest.update(_json([uid, base_sha, checksum]).encode('utf-8') + b'\n')
            progress.advance()
    if expected:
        raise ValueError('周期性观察缺少乐句')
    pearson = None
    if paired > 1:
        sx, sy, sxx, syy, sxy, _ = sums
        variance = max(0., sxx - sx * sx / paired) * max(0., syy - sy * sy / paired)
        if variance > 0.:
            pearson = float(np.clip((sxy - sx * sy / paired) / math.sqrt(variance), -1., 1.))
    return {'status': 'ready', 'recordings': len(recordings), 'phrases': counts,
            'frames': total, 'signal_present_frames': audible, 'audible_paired_frames': paired,
            'periodic_consensus_frames': periodic, 'nonperiodic_consensus_frames': nonperiodic,
            'unknown_frames': total - periodic - nonperiodic,
            'paired_pearson': pearson,
            'paired_mean_absolute_disagreement': float(sums[-1] / paired) if paired else None,
            'acoustic_valid_frames': dict(zip(ACOUSTIC_NAMES, acoustic_counts.tolist(), strict=True)),
            'phrase_digests_sha256': digest.hexdigest()}


def analysis_identity(path: Path, identity: tuple[int, ...], completion: dict) -> dict:
    result = {'sha256': file_sha256(path), 'bytes': identity[2], 'schema': SCHEMA,
              'phrase_digests_sha256': completion['phrase_digests_sha256']}
    if _identity(path) != identity:
        raise ValueError('分析容器在读取期间变化')
    return result


def _stable_inputs(binding: dict) -> dict:
    # 当前周期性观察协议没变。旧值原字节复用，版本和运行时仍保存在它原来的绑定里。
    return {key: value for key, value in binding.items() if key not in ('runtime', 'producer_sha256')}


@contextmanager
def _publication_lock(base: Path):
    # 和基础准备器共用发布锁；耗时分析不持有它，发布前重新核验基础快照。
    path = base.parent / f'.{base.name}.prepare.lock'
    with path.open('x', encoding='utf-8') as handle:
        try:
            handle.write('periodicity-analysis-publication\n')
            handle.flush()
            yield
        finally:
            handle.close()
            path.unlink()


def prepare_analysis(config: Config, output_dir: str | Path, *, num_workers: int, cpu_threads: int) -> dict:
    base = project_path(output_dir, output=True)
    if base == PROJECT_ROOT or not base.is_dir():
        raise ValueError('请指定项目中已发布的二值化目录')
    final = base / config.analysis.filename
    lock = base.parent / f'.{base.name}.{final.name}.lock'
    with FileLock(lock, timeout=0):
        digests, states = _base_snapshot(base)
        records, splits = _load_recordings(base, config)
        with IndexedFeatureReader(base / 'features.data') as existing:
            if len(existing) != len(splits):
                raise ValueError('基础特征容器未覆盖同一批乐句')
        _check_snapshot(base, states)
        analyzer = PeriodicityAnalyzer(config.analysis, cpu_threads=cpu_threads)
        binding = {'base': digests, 'graphs': analyzer.binding, 'runtime': analyzer.runtime_version,
                   'policy': asdict(config.analysis), 'voice_fields': list(SCORE_NAMES), 'mask_fields': list(MASK_NAMES),
                   'acoustic_fields': list(ACOUSTIC_NAMES), 'hf_bands_hz': [list(band) for band in BANDS_HZ],
                   'resampling': 'original_mono_or_declared_mean_to_48000_polyphase',
                   'source_bandwidth': 'min(original_sample_rate/2,24000)_upper_bound_only',
                   'score_type': 'uncalibrated_acoustic_proxies',
                   'producer_sha256': {name: file_sha256(Path(__file__).with_name(name))
                                       for name in ('periodicity.py', 'prepare_analysis.py')}}
        articulation_binding = articulation_store.binding_for(analyzer, binding['producer_sha256'])
        parent = _identity(final) if final.exists() or final.is_symlink() else None
        legacy, legacy_completion = None, None
        if parent is not None:
            if not is_periodicity_data(final):
                raise ValueError('analysis.filename 已被其他文件占用')
            with closing(_db(final, readonly=True)) as saved:
                old_binding = _meta(saved, 'binding')
                old_extra = _meta(saved, 'articulation_binding')
                old_sources = dict(saved.execute('SELECT uid, source_signature FROM recordings'))
                same = (_stable_inputs(old_binding) == _stable_inputs(binding)
                        and len(old_sources) == len(records)
                        and all(old_sources.get(r.uid) == _json(_identity(project_path(r.audio)))
                                for r in records.values()))
                if same:
                    result = _audit(saved, records, splits)
                    if result != _meta(saved, 'completion'):
                        raise ValueError('已发布周期性容器的完成记录与读回不符')
                    if old_extra == articulation_binding:
                        extra = articulation_store.audit(saved, splits, frames_expected=result['frames'])
                        if extra != _meta(saved, 'articulation_completion'):
                            raise ValueError('已发布构音观察与完成记录不符')
                        _check_snapshot(base, states)
                        if _identity(final) != parent:
                            raise ValueError('已发布分析在检查期间变化')
                        return {**result, 'articulation': extra, 'reused': True,
                                'path': final.relative_to(PROJECT_ROOT).as_posix()}
                    legacy = (_meta(saved, 'legacy_analysis_identity')
                              or analysis_identity(final, parent, result))
                    legacy_completion = result
                    binding = old_binding
        stamp = hashlib.sha256(_json([binding, articulation_binding, legacy]).encode('utf-8')).hexdigest()[:20]
        stage = base.parent / f'.{base.name}.{final.name}.{stamp}.partial'
        with closing(_db(stage)) as db:
            if legacy is not None and db.execute('PRAGMA application_id').fetchone() == (0,):
                # 复制已验签的原观察及历史绑定。此次回填只执行主分析图。
                with closing(_db(final, readonly=True)) as saved:
                    if _identity(final) != parent:
                        raise ValueError('原分析在复制前变化')
                    saved.backup(db)
                # 如果来源也含旧构音，只在独立暂存库里移除并重算该层。
                with db:
                    db.execute('BEGIN')
                    db.execute('DROP TABLE IF EXISTS articulation')
                    db.execute("DELETE FROM metadata WHERE key IN ('articulation_binding',"
                               "'articulation_completion','legacy_analysis_identity')")
            _initialise(db, binding)
            existing = _meta(db, 'articulation_binding')
            if existing is None:
                with db:
                    db.execute('BEGIN')
                    articulation_store.create_table(db)
                    _set_meta(db, 'articulation_binding', articulation_binding)
                    if legacy is not None:
                        _set_meta(db, 'legacy_analysis_identity', legacy)
            elif existing != articulation_binding or _meta(db, 'legacy_analysis_identity') != legacy:
                raise ValueError('已有续跑文件的构音协议或原观察绑定不同')
            cached = {uid: (signature, count) for uid, signature, count in db.execute('''
                SELECT r.uid, r.source_signature, COUNT(a.uid) FROM recordings r
                JOIN phrases p ON r.uid=p.source_uid LEFT JOIN articulation a ON p.uid=a.uid
                GROUP BY r.uid''')}
            work = [r for r in records.values()
                    if cached.get(r.uid) != (_json(_identity(project_path(r.audio))), len(r.phrases))]
            if work:
                with db:
                    db.execute("DELETE FROM metadata WHERE key IN ('completion','articulation_completion')")
            observe = partial(_observe, analyzer=analyzer, config=config, preserve_periodicity=legacy is not None)
            with Progress(len(records), '分析录音／对齐构音描述符', unit='录音',
                          initial=len(records) - len(work)) as progress:
                with closing(ordered_bounded_map(observe, work, num_workers)) as observed:
                    pending = 0
                    try:
                        for recording, rows, extra_rows in observed:
                            if legacy is None:
                                db.execute('DELETE FROM recordings WHERE uid=?', (recording[0],))
                                db.execute('INSERT INTO recordings VALUES (?, ?, ?, ?, ?, ?)', recording)
                                db.executemany('INSERT INTO phrases VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)', rows)
                            elif db.execute('SELECT * FROM recordings WHERE uid=?',
                                            (recording[0],)).fetchone() != recording:
                                raise ValueError(f'录音内容与原观察不符：{recording[0]}')
                            db.executemany('INSERT OR REPLACE INTO articulation VALUES (?, ?, ?)', extra_rows)
                            pending += 1
                            if pending == 16:
                                db.commit()
                                progress.advance(pending)
                                pending = 0
                        db.commit()
                        progress.advance(pending)
                    except BaseException:
                        db.rollback()
                        raise
            result = _audit(db, records, splits)
            if legacy_completion is not None and result != legacy_completion:
                raise ValueError('回填改变了原周期性观察，停止发布')
            extra = articulation_store.audit(db, splits, frames_expected=result['frames'])
            with db:
                _set_meta(db, 'completion', result)
                _set_meta(db, 'articulation_completion', extra)
        # 两部分都验证后再替换，同期另一会话修改基础文件或分析版本则保留暂存。
        with _publication_lock(base):
            _check_snapshot(base, states)
            current = _identity(final) if final.exists() or final.is_symlink() else None
            if current != parent:
                raise ValueError('现有分析文件在回填期间变化，暂存结果未覆盖它')
            os.replace(stage, final)
            with closing(PeriodicityReader(final)) as reader:
                if reader.completion != result or reader.articulation != extra:
                    raise ValueError('发布后的分析身份不符')
    return {**result, 'articulation': extra, 'path': final.relative_to(PROJECT_ROOT).as_posix(), 'reused': False}
