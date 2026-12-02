"""在同一个分析数据库内对齐保存构音描述符，保持旧观察表的字节和读法。"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import zlib

import numpy as np

from preprocessing.periodicity import ARTICULATORY_FIELDS, ARTICULATORY_GROUPS, ARTICULATORY_NAMES, file_sha256
from utils.indexed_datasets import feature_digest
from utils.progress import Progress


ARTICULATION_SCHEMA = 'chaosinger.articulation-proxy.v1'
WIDTH = len(ARTICULATORY_NAMES)


def binding_for(analyzer, producer_sha: dict) -> dict:
    return {
        'schema': ARTICULATION_SCHEMA, 'channels': list(ARTICULATORY_NAMES),
        'groups': {group: list(span) for group, span in ARTICULATORY_GROUPS.items()},
        'meaning': 'audio_predicted_sensor_descriptors_uncalibrated_quality',
        'alignment': 'linear_with_both_endpoints_min_quality_and_audible_signal',
        'storage': 'zlib_le_float32_values_and_quality_then_little_order_mask_bits',
        'graph': analyzer.binding['analyzer'], 'runtime': analyzer.runtime_version,
        'producer_sha256': {**producer_sha, Path(__file__).name: file_sha256(Path(__file__))},
    }


def create_table(db):
    # uid 对应同一个乐句及基础特征摘要，外键阻止无来源的构音行混入。
    db.execute("""CREATE TABLE articulation(
        uid TEXT PRIMARY KEY REFERENCES phrases(uid) ON DELETE CASCADE,
        payload BLOB NOT NULL, checksum TEXT NOT NULL) WITHOUT ROWID""")


def encode(arrays: dict[str, np.ndarray]) -> tuple[bytes, str]:
    values, quality, valid = (arrays[name] for name in ARTICULATORY_FIELDS)
    mask_bits = np.packbits(valid, bitorder='little')
    raw = values.tobytes() + quality.tobytes() + mask_bits.tobytes()
    return zlib.compress(raw, level=1), feature_digest(arrays)


def decode(frames: int, payload: bytes, checksum: str, uid: str) -> dict[str, np.ndarray]:
    # 按受验签的帧数限制解压量，任何尾随字节或截断都视为当前乐句损坏。
    count = frames * WIDTH
    block = count * 4
    expected = 2 * block + (count + 7) // 8
    decoder = zlib.decompressobj()
    try:
        raw = decoder.decompress(payload, expected + 1)
    except zlib.error as exc:
        raise ValueError(f'构音观察压缩内容损坏：{uid}') from exc
    if len(raw) != expected or not decoder.eof or decoder.unused_data:
        raise ValueError(f'构音观察长度或压缩边界不符：{uid}')
    bits = np.frombuffer(raw, dtype=np.uint8, offset=block * 2)
    if count % 8 and int(bits[-1]) >> (count % 8):
        raise ValueError(f'构音观察掩码末尾有非法填充：{uid}')
    arrays = dict(zip(ARTICULATORY_FIELDS, (item.reshape(frames, WIDTH) for item in (
        np.frombuffer(raw, dtype='<f4', count=count),
        np.frombuffer(raw, dtype='<f4', count=count, offset=block),
        np.unpackbits(bits, count=count, bitorder='little').view(np.bool_),
    )), strict=True))
    if feature_digest(arrays) != checksum:
        raise ValueError(f'构音观察摘要不一致：{uid}')
    return arrays


def audit(db, splits: dict[str, str], *, frames_expected: int) -> dict:
    """逐句验证质量、掩码、覆盖与摘要，统计按原划分计算。"""
    total = 0
    counts = {'train': 0, 'valid': 0}
    valid_counts = np.zeros(WIDTH, dtype=np.int64)
    group_counts = dict.fromkeys(ARTICULATORY_GROUPS, 0)
    digest = hashlib.sha256()
    with Progress(len(splits), '读回校验 MRI／舌超声／EMA 观察', unit='句') as progress:
        for uid, sha, frames, payload, checksum in db.execute("""
                SELECT a.uid, p.feature_sha, p.frames, a.payload, a.checksum
                FROM articulation a JOIN phrases p USING(uid) ORDER BY a.uid"""):
            values, quality, valid = decode(frames, payload, checksum, uid).values()
            if (not np.isfinite(values).all() or not np.isfinite(quality).all()
                    or np.any(quality < 0.) or np.any(quality > 1.) or np.any((quality > 0.) != valid)
                    or np.any(values[~valid] != 0.)):
                raise ValueError(f'构音观察的有效掩码或质量契约不符：{uid}')
            valid_counts += valid.sum(axis=0)
            for group, (start, stop) in ARTICULATORY_GROUPS.items():
                group_counts[group] += int(valid[:, start:stop].any(axis=-1).sum())
            counts[splits[uid]] += 1
            total += frames
            digest.update(json.dumps([uid, sha, checksum], ensure_ascii=False,
                                     separators=(',', ':')).encode('utf-8') + b'\n')
            progress.advance()
    if sum(counts.values()) != len(splits) or total != frames_expected or db.execute(
            'PRAGMA foreign_key_check(articulation)').fetchone() is not None:
        raise ValueError('构音观察未完整覆盖原乐句和帧轴')
    return {'status': 'ready', 'schema': ARTICULATION_SCHEMA, 'frames': total, 'phrases': counts,
            'group_valid_frames': group_counts, 'channels': WIDTH,
            'channel_valid_frames': dict(zip(ARTICULATORY_NAMES, valid_counts.tolist(), strict=True)),
            'phrase_digests_sha256': digest.hexdigest()}
