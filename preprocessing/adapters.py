"""只读完整乐谱 CSV；原始事件、文件名和两条独立时间轴均不改写。"""
from __future__ import annotations

import csv
import hashlib
import math
import os
from pathlib import Path
import re
from typing import Any, Callable, Iterator

from basics.config import PROJECT_ROOT, project_path

REQUIRED_COLUMNS = frozenset(('name', 'ph_seq', 'ph_dur', 'ph_num', 'note_seq', 'note_dur'))
REST_TOKENS = ('rest', 'R', 'SP', 'AP', 'sil', 'pau', '<rest>')
_NOTE = re.compile(r'^(?P<key>[A-Ga-g])(?P<accidental>[#b]?)(?P<octave>-?\d+)(?P<cents>[+-]\d+(?:\.\d+)?)?$')
_PITCH_CLASS = {'C': 0, 'D': 2, 'E': 4, 'F': 5, 'G': 7, 'A': 9, 'B': 11}


class DatasetError(ValueError):
    """携带可写入报告的来源位置；默认向上抛出，不把坏样本伪装成成功。"""

    def __init__(self, message: str, *, dataset: str, csv_path: str, row: int | None = None,
                 name: str | None = None):
        super().__init__(f'{dataset} / {csv_path} / 行 {row}: {message}')
        self.issue = {'dataset': dataset, 'csv': csv_path, 'row': row, 'name': name,
                      'error_type': type(self).__name__, 'message': message}


def relative_project_path(path: Path) -> str:
    """读取可以位于项目上级；序列化时仍一律写相对项目路径。"""
    return Path(os.path.relpath(path.resolve(), PROJECT_ROOT)).as_posix()


def _relative_child(root: Path, value: str, field: str) -> Path:
    """数据集内部路径不得利用绝对路径或 .. 逃离已配置的根目录。"""
    path = Path(value)
    if path.is_absolute() or path.drive or path.root:
        raise ValueError(f'{field} 必须是相对路径：{value!r}')
    resolved = (root / path).resolve()
    if not resolved.is_relative_to(root):
        raise ValueError(f'{field} 不能离开数据集根目录：{value!r}')
    return resolved


def dataset_paths(dataset_config: dict[str, Any]) -> tuple[Path, Path]:
    """显式选定唯一 transcriptions.csv；绝不搜索目录里的报告 CSV 或四列表。"""
    root_value = dataset_config['root']
    if not isinstance(root_value, str) or Path(root_value).root:
        raise ValueError('root 必须是相对项目的路径，可明确使用 ../../')
    root = project_path(root_value)
    csv_path = _relative_child(root, dataset_config.get('transcriptions', 'raw/transcriptions.csv'), 'transcriptions')
    audio_dir = _relative_child(root, dataset_config.get('audio_dir', 'raw/wavs'), 'audio_dir')
    if csv_path.name.casefold() != 'transcriptions.csv':
        raise ValueError('本适配器只接受明确的 transcriptions.csv，不接受统计或检查报告')
    return csv_path, audio_dir


def parse_note_name(token: str, rest_tokens=REST_TOKENS) -> tuple[float | None, float]:
    """返回浮点 MIDI 和原始音分偏移；例如 G#4-6 为 67.94，休止单独为 None。"""
    if token.casefold() in {str(item).casefold() for item in rest_tokens}:
        return None, 0.0
    match = _NOTE.fullmatch(token)
    if match is None:
        raise ValueError(f'无法识别音名 {token!r}；需要 C4、A#3、G#4-6、D4+39 或显式休止')
    accidental = {'': 0, '#': 1, 'b': -1}[match['accidental']]
    base = 12 * (int(match['octave']) + 1) + _PITCH_CLASS[match['key'].upper()] + accidental
    cents = float(match['cents'] or 0)
    midi = base + cents / 100
    if not math.isfinite(midi) or not math.isfinite(cents):
        raise ValueError(f'音名包含非有限音高：{token!r}')
    return float(midi), cents


def _durations(value: str, field: str) -> list[float]:
    result = [float(item) for item in value.split()]
    if not result or any(not math.isfinite(item) or item < 0 for item in result):
        raise ValueError(f'{field} 必须是非空、有限、非负秒数列表；零事件只保存在 metadata')
    if math.fsum(result) <= 0:
        raise ValueError(f'{field} 不能整列为零')
    return result


def _integers(value: str, field: str, *, binary: bool = False) -> list[int]:
    # ph_num 仅保留原始分组证据，不能用于把音素强配给音符。
    result = []
    for item in value.split():
        if re.fullmatch(r'\d+', item) is None:
            raise ValueError(f'{field} 必须为非负整数列表：{item!r}')
        number = int(item)
        if binary and number not in (0, 1):
            raise ValueError(f'{field} 只允许 0/1')
        result.append(number)
    if not result:
        raise ValueError(f'{field} 不能为空')
    return result


def _events(labels: list[str], durations: list[float]) -> list[dict[str, Any]]:
    """累积真实秒数；零时长事件保留原下标和时间，不增补一帧。"""
    if len(labels) != len(durations):
        raise ValueError(f'事件数 {len(labels)} 与时长数 {len(durations)} 不一致')
    result, position = [], 0.0
    for index, (label, duration) in enumerate(zip(labels, durations)):
        end = position + duration
        result.append({'index': index, 'label': label, 'start': position, 'end': end,
                       'duration': duration, 'zero_duration': duration == 0})
        position = end
    return result


def _resolve_identity(spec: str | dict[str, Any], name: str, field: str,
                      row: dict[str, Any] | None = None) -> tuple[str, dict[str, Any]]:
    """身份和语言只按配置解释；配置选择与未匹配回退均进入 metadata。"""
    if isinstance(spec, str):
        spec = {'mode': 'constant', 'value': spec}
    if not isinstance(spec, dict):
        raise ValueError(f'{field} 必须配置为字符串或映射')
    mode = spec.get('mode', 'constant')
    detail = {'mode': mode, 'assumption': spec.get('assumption', 'configuration_choice')}
    if field == 'speaker':
        # 来源训练 ID 与已核验的真实个人身份是两种证据，常量配置也不冒充个人身份核验。
        detail['person_identity_verified'] = bool(spec.get('verified_identity', False))
    if mode == 'constant':
        value = spec['value']
    elif mode == 'column':
        column = spec['column']
        if row is None or column not in row:
            raise ValueError(f'{field} 声明的 CSV 列不存在：{column}')
        value = row[column]
        detail['column'] = column
    elif mode == 'regex':
        match = re.search(spec['pattern'], name)
        if match is None:
            raise ValueError(f'{field} 正则未匹配 {name!r}；请调整配置，不能猜测身份')
        captures = match.groupdict()
        missing = [key for key, value in captures.items() if value is None]
        defaults = spec.get('optional_group_defaults', {})
        for key in missing:
            if key not in defaults:
                raise ValueError(f'{field} 可选分组 {key} 缺值且未声明默认来源标签')
            captures[key] = defaults[key]
        value = spec.get('template', '{identity}').format(**captures)
        detail['pattern'] = spec['pattern']
        detail['matched'] = match.group(0)
        detail['captures'] = captures
        detail['optional_groups_missing'] = missing
        detail['identity_uncertain'] = bool(missing)
        if missing:
            detail['person_identity_verified'] = False
            detail['uncertainty_reason'] = 'missing_source_index_not_a_verified_person_identity'
    elif mode == 'rules':
        for index, rule in enumerate(spec.get('rules', [])):
            if re.search(rule['pattern'], name):
                value = rule['value']
                detail['rule_index'] = index
                break
        else:
            if 'default' not in spec:
                raise ValueError(f'{field} 没有匹配规则也没有显式 default：{name!r}')
            value = spec['default']
            detail['used_default'] = True
    else:
        raise ValueError(f'未知 {field}.mode：{mode}')
    if not isinstance(value, str) or not value.strip() or '\x00' in value:
        raise ValueError(f'{field} 结果必须是非空字符串')
    if spec.get('casefold', False):
        value = value.casefold()
    detail['resolved'] = value
    return value, detail


def _resolve_group(spec: dict[str, Any], name: str, global_aliases: dict[str, str],
                   row: dict[str, Any] | None = None) -> tuple[str, dict[str, Any]]:
    """先执行明确的歌曲提取，再应用别名；无法识别时按整个来源保守隔离。"""
    namespace = spec['namespace']
    if not isinstance(namespace, str) or not namespace:
        raise ValueError('group.namespace 必须是非空字符串')
    candidate = name[:-4] if name.casefold().endswith('.wav') else name
    original = candidate
    for rewrite in spec.get('rewrites', []):
        candidate = re.sub(rewrite['pattern'], rewrite.get('replacement', ''), candidate)
    mode = spec.get('mode', 'regex')
    resolved = False
    if mode == 'source':
        song = '__unresolved_source__'
    elif mode == 'recording':
        song, resolved = candidate, True
    elif mode == 'column':
        column = spec['column']
        if row is None or not isinstance(row.get(column), str) or not row[column].strip() or '\x00' in row[column]:
            raise ValueError(f'歌曲分组的 CSV 列缺失或为空：{column}')
        song, resolved = row[column], True
    elif mode == 'regex':
        match = re.search(spec['pattern'], candidate)
        if match:
            song = spec.get('template', '{song}').format(**match.groupdict())
            resolved = bool(song)
        elif spec.get('fallback', 'error') == 'source':
            song = '__unresolved_source__'
        else:
            raise ValueError(f'无法恢复歌曲分组 {name!r}；请配置 group.pattern 或 song_aliases')
    else:
        raise ValueError(f'未知 group.mode：{mode}')
    if not isinstance(song, str) or not song:
        raise ValueError('歌曲分组结果不能为空')
    local_aliases = spec.get('aliases', {})
    if original in local_aliases or song in local_aliases:
        song = local_aliases.get(original, local_aliases.get(song))
        resolved = True
    group = f'{namespace}:{song}'
    alias = global_aliases.get(group)
    if alias is not None:
        group, resolved = alias, True
    if not isinstance(group, str) or not group:
        raise ValueError('song_aliases 的目标必须是非空的全局歌曲标识')
    verified = bool(spec.get('verified_song_identity', False)) and resolved
    return group, {'namespace': namespace, 'source_recording': original, 'candidate': candidate,
                   'mode': mode, 'column': spec.get('column'), 'resolved_song': song,
                   'identity_resolved': resolved, 'identity_verified': verified,
                   'global_alias_applied': alias is not None,
                   'generalization_status': 'song_identity_audited' if verified else 'cannot_prove_unseen_song_generalization',
                   'assumption': spec.get('assumption', 'unverified_filename_heuristic'),
                   'unresolved_policy': 'all_unresolved_records_share_one_source_group'}


def _parse_row(row: dict[str, Any], config: dict[str, Any], csv_path: Path, audio_dir: Path,
               line_number: int) -> dict[str, Any]:
    if None in row or any(row.get(field) is None for field in REQUIRED_COLUMNS):
        raise ValueError('CSV 行列数与表头不一致；请检查逗号、引号和空字段')
    # 只对序列字段分词。name 原样保存，不能用 split()/join() 毁掉 Unicode 文件名中的空格。
    name = row['name']
    if not name or not name.strip() or '\x00' in name:
        raise ValueError('name 不能为空或含 NUL')
    audio_name = name if name.casefold().endswith('.wav') else name + '.wav'
    audio_path = _relative_child(audio_dir, audio_name, 'name')
    if not audio_path.is_file():
        raise ValueError(f'找不到 CSV 指定音频：{relative_project_path(audio_path)}')
    phones = row['ph_seq'].split()
    phone_durations = _durations(row['ph_dur'], 'ph_dur')
    note_names = row['note_seq'].split()
    note_durations = _durations(row['note_dur'], 'note_dur')
    ph_num = _integers(row['ph_num'], 'ph_num')
    phone_events = _events(phones, phone_durations)
    note_events = _events(note_names, note_durations)
    slurs = _integers(row['note_slur'], 'note_slur', binary=True) if row.get('note_slur', '').strip() else None
    if 'note_slur' in row and slurs is None:
        raise ValueError('存在 note_slur 列时，每行必须提供完整 0/1 列表')
    if slurs is not None and len(slurs) != len(note_events):
        raise ValueError('note_slur 与 note_seq 数量不一致')
    for index, event in enumerate(note_events):
        midi, cents = parse_note_name(event['label'], config.get('rest_tokens', REST_TOKENS))
        event.update(midi=midi, rest=midi is None, cents=cents,
                     slur=None if slurs is None else slurs[index])
    singer, speaker_detail = _resolve_identity(config['speaker'], name, 'speaker', row)
    language, language_detail = _resolve_identity(config['language'], name, 'language', row)
    group, group_detail = _resolve_group(config['group'], name, config.get('_song_aliases', {}), row)
    source_csv = relative_project_path(csv_path)
    digest = hashlib.sha256((source_csv + '\0' + name).encode('utf-8')).hexdigest()[:24]
    positive_phones = [event for event in phone_events if event['duration'] > 0]
    positive_notes = [event for event in note_events if event['duration'] > 0]
    total_phone = math.fsum(phone_durations)
    total_note = math.fsum(note_durations)
    return {'schema_version': 3, 'uid': f'{config["name"]}:{digest}', 'dataset': config['name'],
            'singer': singer, 'language': language, 'audio': relative_project_path(audio_path), 'group': group,
            'phones': [event['label'] for event in positive_phones],
            'phone_durations': [event['duration'] for event in positive_phones],
            'note_midi': [event['midi'] for event in positive_notes],
            'note_durations': [event['duration'] for event in positive_notes],
            'metadata': {'source_family': config.get('source', config['name']), 'source_csv': source_csv,
                         'source_row': line_number, 'source_name': name,
                         'dataset_configuration': config.get('_configuration', {'format': 'explicit_adapter'}),
                         'phone_events': phone_events, 'note_events': note_events,
                         'source_audio':row.get('source_audio'), 'source_start_s':row.get('source_start_s'),
                         'source_end_s':row.get('source_end_s'),
                         'ph_num': ph_num, 'ph_num_raw': row['ph_num'], 'ph_num_used_for_alignment': False,
                         'note_slur_raw': row.get('note_slur'),
                         'phone_total_seconds': total_phone, 'note_total_seconds': total_note,
                         'phone_minus_note_seconds': total_phone - total_note,
                         'speaker_resolution': speaker_detail, 'language_resolution': language_detail,
                         'group_resolution': group_detail, 'style': config.get('style'),
                         'acoustic_acceptance': 'not_validated', 'listening_acceptance': 'not_performed',
                         'physiology_acceptance': 'not_measured'}}


def iter_dataset(dataset_config: dict[str, Any], *,
                 on_error: Callable[[dict[str, Any]], None] | None = None,
                 selection_report: dict[str, Any] | None = None) -> Iterator[dict[str, Any]]:
    """默认遇错即抛出；prepare 可收集错误继续审计，但有任何错误都不发布新训练集。"""
    name = dataset_config.get('name', '<unnamed>')
    source = str(dataset_config.get('transcriptions', 'raw/transcriptions.csv'))
    try:
        include = re.compile(dataset_config['include_regex']) if 'include_regex' in dataset_config else None
        exclude = re.compile(dataset_config['exclude_regex']) if 'exclude_regex' in dataset_config else None
        if selection_report is not None:
            selection_report.update(scanned_rows=0, selected_rows=0, excluded_rows=0,
                                    include_regex=dataset_config.get('include_regex'),
                                    exclude_regex=dataset_config.get('exclude_regex'))
        csv_path, audio_dir = dataset_paths(dataset_config)
        source = relative_project_path(csv_path)
        with csv_path.open('r', encoding='utf-8-sig', newline='') as handle:
            reader = csv.DictReader(handle, strict=True)
            columns = reader.fieldnames
            if not columns or len(set(columns)) != len(columns) or not REQUIRED_COLUMNS <= set(columns):
                raise ValueError(f'需要完整 6/7 列乐谱 {sorted(REQUIRED_COLUMNS)} [note_slur]；'
                                 f'实际表头 {columns!r}，四列 Excel 或报告 CSV 不能使用')
            for field in ('speaker', 'group'):
                spec = dataset_config.get(field)
                if isinstance(spec, dict) and spec.get('mode') == 'column' and spec['column'] not in columns:
                    raise ValueError(f'{field} 声明的 CSV 列不存在：{spec["column"]}')
            seen_audio: set[str] = set()
            for row in reader:
                try:
                    if selection_report is not None:
                        selection_report['scanned_rows'] += 1
                    if (None in row or any(value is None for value in row.values()) or
                            not isinstance(row.get('name'), str) or not row['name'].strip() or '\x00' in row['name']):
                        raise ValueError('CSV 行列数或 name 无效；筛选不能隐藏损坏的文件名/列结构')
                    if ((include is not None and include.search(row['name']) is None) or
                            (exclude is not None and exclude.search(row['name']) is not None)):
                        if selection_report is not None:
                            selection_report['excluded_rows'] += 1
                        continue
                    if selection_report is not None:
                        selection_report['selected_rows'] += 1
                    record = _parse_row(row, dataset_config, csv_path, audio_dir, reader.line_num)
                    audio_key = os.path.normcase(str(project_path(record['audio'])))
                    if audio_key in seen_audio:
                        raise ValueError(f'同一 CSV 重复引用音频：{record["audio"]}')
                    seen_audio.add(audio_key)
                except (ValueError, KeyError, TypeError, OSError) as exc:
                    error = DatasetError(str(exc), dataset=name, csv_path=source,
                                         row=reader.line_num, name=row.get('name'))
                    if on_error is None:
                        raise error from exc
                    on_error(error.issue)
                    continue
                yield record
    except DatasetError:
        raise
    except (ValueError, KeyError, TypeError, OSError, csv.Error, UnicodeError, re.error) as exc:
        error = DatasetError(str(exc), dataset=name, csv_path=source)
        if on_error is None:
            raise error from exc
        on_error(error.issue)
