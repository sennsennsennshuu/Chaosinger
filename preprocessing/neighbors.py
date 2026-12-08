"""G节同源相邻拓扑：只使用可验证的原录音时间，不由文件编号推断停顿。

完整标注可提供source_audio/source_start_s/source_end_s；自动切片带原曲绝对时间。
没有这些证据的独立片段保持prev_uid=None，训练仍可走同歌手同音色随机前窗。
"""
from __future__ import annotations
from collections import defaultdict
import math


def attach_neighbors(records, *, max_gap_seconds=3.):
    groups = defaultdict(list)
    for record in records:
        source = record['source_record']
        source['prev_uid'] = None
        origin = source.get('auto_origin') or {}
        start = origin.get('source_start_s', origin.get('source_offset_s', source.get('source_start_s')))
        end = origin.get('source_end_s', source.get('source_end_s'))
        start = None if start in (None, '') else start
        end = None if end in (None, '') else end
        duration = float(record.get('duration_seconds', 0.))
        if not math.isfinite(duration) or duration <= 0:
            raise ValueError('同源切片必须有有限正时长')
        original = origin.get('source_audio') or source.get('source_audio') or record['audio']
        source.update(source_audio=original, speaker_id=int(record['alignment']['speaker_id']))
        if start is None:
            if end is not None:
                raise ValueError('source_end_s不能缺少对应source_start_s')
            source.update(source_start_s=None, source_end_s=None, source_timing_kind='unknown_source_seconds')
            continue
        start = float(start)
        end = float(end) if end is not None else start + duration
        if not math.isfinite(start + end) or not 0 <= start < end:
            raise ValueError('同源切片起止时刻不合法')
        if abs((end - start) - duration) > max(.025, duration * 1e-4):
            raise ValueError('同源切片原曲时轴与真实音频时长不闭合')
        source.update(source_start_s=start, source_end_s=end, source_timing_kind='measured_source_seconds')
        key = (source['speaker_id'], record['dataset_name'], original, record['split'])
        groups[key].append(record)
    for rows in groups.values():
        rows.sort(key=lambda r: (r['source_record']['source_start_s'], r['uid']))
        previous = None
        for record in rows:
            source = record['source_record']
            if previous is not None:
                old = previous['source_record']
                gap = source['source_start_s'] - old['source_end_s']
                limit = min(float(source.get('neighbor_max_gap_seconds', max_gap_seconds)),
                            float(old.get('neighbor_max_gap_seconds', max_gap_seconds)))
                if not math.isfinite(limit) or limit < 0:
                    raise ValueError('neighbor_max_gap_seconds必须为有限非负值')
                current_origin = source.get('auto_origin') or {}
                old_origin = old.get('auto_origin') or {}
                # 自动标注已经过滤的中间片不允许被重新跨越；保留原切片直接前驱证据。
                direct = not current_origin or ('uid' not in current_origin and 'prev_uid' not in current_origin) or (
                    current_origin.get('prev_uid') is not None and
                    current_origin.get('prev_uid') == old_origin.get('uid'))
                if direct and -1e-6 <= gap <= limit:
                    source['prev_uid'] = previous['uid']
            previous = record
    return records
