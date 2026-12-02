"""不改活跃事件文件的 ACO 展示镜像，保留当前预览和恢复会话标记。

训练进程继续写原审计事件。此处按完整 TFRecord 边界增量复制，筛选无关
Scalar 和已被 aux／diff 替代的旧预览；输入尾部写到一半时等待下轮，绝不补造记录。游标在镜像 fsync
后原子提交，崩溃恢复只回收自己未提交的尾部，不截断原始训练日志。
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import struct
import uuid

from tensorboard.compat.proto.event_pb2 import Event
from tensorboard.compat.proto.summary_pb2 import Summary
from tensorboard.summary.writer.record_writer import RecordWriter, masked_crc32c

from training.tensorboard import acoustic_scalar_tag


VIEW_POLICY_VERSION = 4


def filter_acoustic_event(data: bytes) -> tuple[bytes | None, list[str]]:
    """筛选旧卡片并归并 GT 名称；保留媒体载荷及 SessionLog。"""
    event = Event.FromString(data)
    if not event.HasField('summary'):
        return data, []
    kept, removed, changed = [], [], False
    for value in event.summary.value:
        scalar = (value.WhichOneof('value') == 'simple_value'
                  or (value.WhichOneof('value') == 'tensor'
                      and value.metadata.plugin_data.plugin_name == 'scalars'))
        if scalar and not acoustic_scalar_tag(value.tag):
            removed.append(value.tag)
            changed = True
        elif (value.WhichOneof('value') == 'image'
              and re.fullmatch(r'preview/sample_\d+/(?:mel|mel_absolute_error_0_to_30_db)', value.tag)):
            # 旧二联频谱仅到 4k；当前 aux／diff 频谱独立保留，原事件不删除。
            changed = True
        elif value.WhichOneof('value') == 'audio' and (match := re.fullmatch(r'gt_(\d+)', value.tag)):
            # 启动阶段已经发布的原录音归入同一条样本的 gt，不再多占一组。
            alias = Summary.Value()
            alias.CopyFrom(value)
            alias.tag = f'preview/sample_{int(match.group(1)):02d}/gt'
            kept.append(alias)
            changed = True
        elif (value.WhichOneof('value') == 'audio'
              and re.fullmatch(r'preview/sample_\d+/(?:reference|generated)', value.tag)):
            # 旧进程仍可能发布二联试听；原事件留存审计，展示统一使用新三联。
            changed = True
        else:
            kept.append(value)
    if not changed:
        return data, []
    if not kept:
        return None, removed
    del event.summary.value[:]
    event.summary.value.extend(kept)
    return event.SerializeToString(), removed


def _atomic_json(path: Path, value: dict) -> None:
    temporary = path.with_name(f'.{path.name}.{uuid.uuid4().hex}.tmp')
    with temporary.open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(value, stream, ensure_ascii=False, sort_keys=True)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


class AcousticEventView:
    """一个唯一进程维护一个展示目录；原 run 和 VAR 目录从不写入。"""

    def __init__(self, source: Path, destination: Path):
        self.source, self.destination = Path(source).resolve(), Path(destination).resolve()
        if self.source == self.destination or self.source in self.destination.parents:
            raise ValueError('展示目录必须独立于原事件目录')
        self.destination.mkdir(parents=True, exist_ok=True)
        self.state_path = self.destination / 'view_state.json'
        self.state = (json.loads(self.state_path.read_text(encoding='utf-8'))
                      if self.state_path.exists() else {'source': str(self.source),
                                                       'policy_version': VIEW_POLICY_VERSION, 'files': {}})
        if (self.state.get('source') != str(self.source)
                or self.state.get('policy_version') != VIEW_POLICY_VERSION):
            raise ValueError('展示游标绑定的原 run 或筛选版本已变化，须使用新的独立展示目录')
        self.recovered: set[str] = set()

    def sync(self) -> dict:
        copied = scanned = 0
        removed: set[str] = set()
        for source in sorted(self.source.glob('events.out.tfevents.*')):
            if not source.is_file() or source.is_symlink():
                raise ValueError('原事件必须为普通文件')
            stat = source.stat()
            cursor = self.state['files'].setdefault(source.name, {
                'input_offset': 0, 'output_size': 0, 'identity': [stat.st_dev, stat.st_ino]})
            if cursor['identity'] != [stat.st_dev, stat.st_ino] or stat.st_size < cursor['input_offset']:
                raise ValueError('原事件文件被替换或缩短，停止镜像以保留证据')
            target = self.destination / source.name
            if source.name not in self.recovered:
                if target.is_symlink():
                    raise ValueError('展示文件不能为链接')
                with target.open('a+b') as writer:
                    if writer.tell() < cursor['output_size']:
                        raise ValueError('已提交展示记录缺失')
                    # 只去除上次写入成功但游标尚未提交的自有尾部。
                    writer.truncate(cursor['output_size'])
                self.recovered.add(source.name)
            with source.open('rb') as reader, target.open('ab') as output:
                reader.seek(cursor['input_offset'])
                writer = RecordWriter(output)
                while True:
                    start = reader.tell()
                    header = reader.read(12)
                    if len(header) < 12:
                        break
                    length, crc = struct.unpack('<QI', header)
                    if masked_crc32c(header[:8]) != crc or length > 1 << 30:
                        raise ValueError('原事件 TFRecord 头损坏')
                    payload, footer = reader.read(length), reader.read(4)
                    if len(payload) != length or len(footer) < 4:
                        reader.seek(start)
                        break
                    if masked_crc32c(payload) != struct.unpack('<I', footer)[0]:
                        raise ValueError('原事件 TFRecord 数据校验失败')
                    filtered, tags = filter_acoustic_event(payload)
                    if filtered is not None:
                        writer.write(filtered)
                        copied += 1
                    removed.update(tags)
                    scanned += 1
                    cursor['input_offset'] = reader.tell()
                writer.flush()
                os.fsync(output.fileno())
                cursor['output_size'] = output.tell()
            # 每份事件分别提交游标，恢复时不会重复上一份文件的数据。
            _atomic_json(self.state_path, self.state)
        return {'scanned': scanned, 'copied': copied, 'removed_scalar_tags': sorted(removed),
                'source_files': len(self.state['files'])}
