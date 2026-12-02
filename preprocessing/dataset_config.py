"""通用数据来源配置：固定语言、显式身份与筛选，不根据目录或语料名字切换行为。

常规来源只声明 raw_data_dir/speaker/language。多歌手、共享 CSV、歌曲分组
均由同样的公开字段描述；任意用户的数据都走同一条读取路径。
本模块只读取配置并校验声明，不扫描 CSV、音频或创建 prepared。
"""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import os
import re
from typing import Any

import yaml

from basics.config import project_path

_COMMON_FIELDS = {'name', 'source', 'speaker', 'language', 'test_prefixes', 'group',
                  'rest_tokens', 'style', 'include_regex', 'exclude_regex',
                  'channel_policy'}
_SIMPLE_FIELDS = _COMMON_FIELDS | {'raw_data_dir', 'transcriptions', 'audio_dir'}
_LEGACY_FIELDS = _COMMON_FIELDS | {'root', 'transcriptions', 'audio_dir'}


class _DatasetLoader(yaml.SafeLoader):
    def construct_mapping(self, node, deep=False):
        """拒绝显式重复键，允许通过 YAML 锚点公开复用规则。"""
        seen = set()
        for key, _ in node.value:
            if key.tag == 'tag:yaml.org,2002:merge':
                continue
            name = self.construct_object(key, deep=False)
            if not isinstance(name, str) or name in seen:
                raise ValueError(f'数据来源 YAML 键必须是唯一字符串：{name!r}')
            seen.add(name)
        return super().construct_mapping(node, deep=deep)


def _nonempty(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value.strip() or '\x00' in value:
        raise ValueError(f'{field} 必须是非空字符串')
    return value


def _plain_tree(value: Any, active: set[int] | None = None) -> None:
    """允许公开复用 YAML 锚点，拒绝递归锚点与非字符串字段名。"""
    if not isinstance(value, (dict, list)):
        return
    active = set() if active is None else active
    identity = id(value)
    if identity in active:
        raise ValueError('数据来源不能包含循环 YAML 锚点')
    active.add(identity)
    try:
        if isinstance(value, dict) and any(not isinstance(key, str) for key in value):
            raise ValueError('数据来源的键必须为字符串')
        for item in value.values() if isinstance(value, dict) else value:
            _plain_tree(item, active)
    finally:
        active.remove(identity)


def _prefixes(value: Any) -> list[str]:
    if not isinstance(value, list):
        raise ValueError('test_prefixes 必须为文件名前缀列表')
    result = [_nonempty(item, 'test_prefixes') for item in value]
    if len(set(result)) != len(result):
        raise ValueError('test_prefixes 不能重复')
    return result


def _pattern(value: Any, field: str) -> re.Pattern:
    try:
        return re.compile(_nonempty(value, field))
    except re.error as error:
        raise ValueError(f'{field} 正则无效：{error}') from error


def _template(value: Any, captures: dict[str, int], field: str) -> None:
    """提前验证命名分组替换，避免训练准备到某行才发现模板拼错。"""
    template = _nonempty(value, field)
    try:
        template.format(**{name: 'example' for name in captures})
    except (KeyError, IndexError, AttributeError, ValueError) as error:
        raise ValueError(f'{field} 与正则命名分组不一致：{error}') from error


def _speaker(value: Any) -> str | dict[str, Any]:
    if isinstance(value, str):
        _nonempty(value, 'speaker')
        if value.casefold() == 'auto':
            raise ValueError('speaker: auto 已移除；请填写歌手名称，或显式声明 column/regex 规则')
        return value
    if not isinstance(value, dict):
        raise ValueError('speaker 必须是歌手名称或显式的 constant/column/regex 映射')
    mode = value.get('mode', 'constant')
    shared = {'mode', 'assumption', 'verified_identity', 'casefold'}
    allowed = {'constant': {'value'}, 'column': {'column'},
               'regex': {'pattern', 'template', 'optional_group_defaults'}}
    if mode not in allowed or set(value) - shared - allowed[mode]:
        raise ValueError('speaker 映射仅支持 constant/column/regex 及该模式的明确字段')
    for key in ('verified_identity', 'casefold'):
        if key in value and type(value[key]) is not bool:
            raise ValueError(f'speaker.{key} 必须为布尔值')
    if mode == 'constant':
        fixed = _nonempty(value.get('value'), 'speaker.value')
        if fixed.casefold() == 'auto':
            raise ValueError('speaker.value 必须是明确歌手名称，不能为 auto')
    elif mode == 'column':
        _nonempty(value.get('column'), 'speaker.column')
    else:
        pattern = _pattern(value.get('pattern'), 'speaker.pattern')
        _template(value.get('template', '{identity}'), pattern.groupindex, 'speaker.template')
        defaults = value.get('optional_group_defaults', {})
        if not isinstance(defaults, dict) or set(defaults) - set(pattern.groupindex):
            raise ValueError('speaker.optional_group_defaults 只能声明真实命名分组')
        for item in defaults.values():
            _nonempty(item, 'speaker.optional_group_defaults')
    return deepcopy(value)


def _group(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError('group 必须是显式映射')
    _nonempty(value.get('namespace'), 'group.namespace')
    mode = value.get('mode', 'regex')
    if mode not in ('source', 'recording', 'regex', 'column'):
        raise ValueError('group.mode 只支持 source/recording/regex/column')
    common = {'mode', 'namespace', 'assumption', 'verified_song_identity', 'aliases'}
    specific = {'regex': {'pattern', 'template', 'fallback', 'rewrites'}, 'column': {'column'},
                'source': set(), 'recording': {'rewrites'}}
    if set(value) - common - specific[mode]:
        raise ValueError(f'group.{mode} 存在未知字段')
    if 'verified_song_identity' in value and type(value['verified_song_identity']) is not bool:
        raise ValueError('group.verified_song_identity 必须为布尔值')
    if mode == 'regex':
        pattern = _pattern(value.get('pattern'), 'group.pattern')
        _template(value.get('template', '{song}'), pattern.groupindex, 'group.template')
        if value.get('fallback', 'error') not in ('error', 'source'):
            raise ValueError('group.fallback 仅支持 error/source')
    if mode == 'column':
        _nonempty(value.get('column'), 'group.column')
    aliases = value.get('aliases', {})
    if not isinstance(aliases, dict):
        raise ValueError('group.aliases 必须为映射')
    for key, item in aliases.items():
        _nonempty(key, 'group.aliases')
        _nonempty(item, 'group.aliases')
    rewrites = value.get('rewrites', [])
    if not isinstance(rewrites, list):
        raise ValueError('group.rewrites 必须为显式替换规则列表')
    for rule in rewrites:
        if not isinstance(rule, dict) or set(rule) - {'pattern', 'replacement'}:
            raise ValueError('group.rewrites 只允许 pattern/replacement')
        pattern = _pattern(rule.get('pattern'), 'group.rewrites.pattern')
        if not isinstance(rule.get('replacement', ''), str):
            raise ValueError('group.rewrites.replacement 必须是字符串')
        try:
            pattern.sub(rule.get('replacement', ''), '')
        except re.error as error:
            raise ValueError(f'group.rewrites.replacement 引用无效：{error}') from error
    return deepcopy(value)


def _normalize(entry: dict[str, Any]) -> dict[str, Any]:
    simple = 'raw_data_dir' in entry
    unknown = set(entry) - (_SIMPLE_FIELDS if simple else _LEGACY_FIELDS)
    if unknown:
        note = '；spk_id 从显式身份表自动生成，无需填写' if 'spk_id' in unknown else ''
        raise ValueError(f'数据来源存在未知字段：{sorted(unknown)}{note}')
    root_field = 'raw_data_dir' if simple else 'root'
    if not {root_field, 'speaker', 'language'} <= entry.keys():
        raise ValueError('数据来源需要 raw_data_dir/speaker/language')
    root = _nonempty(entry[root_field], root_field)
    project_path(root)
    speaker = _speaker(entry['speaker'])
    language = _nonempty(entry['language'], 'language')
    if language.casefold() == 'auto':
        raise ValueError('language 必须是固定语言；共享 CSV 请按语言拆成带 include_regex/exclude_regex 的条目')
    name = entry.get('name')
    if name is None:
        if not isinstance(speaker, str):
            raise ValueError('使用歌手列或正则时请显式填写 name，避免来源名称随数据变化')
        name = f'{speaker}_{language}'
    name = _nonempty(name, 'name')
    result = {key: deepcopy(value) for key, value in entry.items() if key != root_field}
    result.update(name=name, root=root, speaker=speaker, language=language)
    result.setdefault('source', name)
    if 'channel_policy' in result and result['channel_policy'] not in ('reject', 'mean'):
        raise ValueError('来源 channel_policy 仅支持 reject/mean，省略时沿用主配置')
    _nonempty(result['source'], 'source')
    result.setdefault('transcriptions', 'transcriptions.csv' if simple else 'raw/transcriptions.csv')
    result.setdefault('audio_dir', 'wavs' if simple else 'raw/wavs')
    for field in ('transcriptions', 'audio_dir'):
        _nonempty(result[field], field)
    # 默认把完整录音名作为候选组，不剥切片数字、不识别歌名，也不声称歌曲身份已核验。
    default_group = {'mode': 'recording', 'namespace': speaker if isinstance(speaker, str) else name,
                     'verified_song_identity': False, 'assumption': '未提供歌曲标注；完整录音名仅作为候选分组'}
    result['group'] = _group(entry.get('group', default_group))
    result['test_prefixes'] = _prefixes(entry.get('test_prefixes', []))
    for field in ('include_regex', 'exclude_regex'):
        if field in result:
            _pattern(result[field], field)
    result['_configuration'] = {'format': 'generic_csv', 'adapter': 'csv', 'adapter_version': 2,
                                'raw_data_dir': root, 'speaker': deepcopy(speaker), 'language': language,
                                'selection': {key: result[key] for key in ('include_regex', 'exclude_regex') if key in result}}
    return result


def claim_csv_source(seen: dict[str, list[dict[str, Any]]], source: dict[str, Any], csv_path: Path) -> None:
    """共享 CSV 必须显式筛选；是否实际重叠由准备阶段的音频唯一性检查最终决定。"""
    key = os.path.normcase(str(csv_path.resolve()))
    previous = seen.get(key, [])
    filtered = any(field in source for field in ('include_regex', 'exclude_regex'))
    if previous and (not filtered or any(not item['filtered'] for item in previous)):
        raise ValueError('共享同一 CSV 的每个条目都必须声明 include_regex/exclude_regex；不能重复读取全部样本')
    selector = tuple(source.get(field) for field in ('include_regex', 'exclude_regex'))
    if any(item['selector'] == selector for item in previous):
        raise ValueError('同一 CSV 出现重复筛选条件；请合并条目或明确划分样本')
    seen.setdefault(key, []).append({'name': source['name'], 'filtered': filtered, 'selector': selector})


def load_sources(config_path: str | Path, dataset_names=None) -> list[dict[str, Any]]:
    """使用同一契约展开所有来源；改变目录名字不会改变身份、语言或歌曲解析。"""
    with project_path(config_path).open(encoding='utf-8-sig') as handle:
        document = yaml.load(handle, Loader=_DatasetLoader)
    _plain_tree(document)
    if (not isinstance(document, dict) or type(document.get('schema_version', 2)) is not int or
            document.get('schema_version', 2) not in (1, 2) or not isinstance(document.get('datasets'), list)):
        raise ValueError('数据来源需要 datasets 列表；schema_version 可省略')
    if set(document) - {'schema_version', 'datasets', 'song_aliases'}:
        raise ValueError('数据来源顶层只允许 datasets/song_aliases/schema_version')
    aliases = document.get('song_aliases', {})
    if not isinstance(aliases, dict):
        raise ValueError('song_aliases 必须为来源 group 到全局歌曲身份的映射')
    for key, value in aliases.items():
        _nonempty(key, 'song_aliases')
        _nonempty(value, 'song_aliases')
    requested = None
    if dataset_names is not None:
        requested = [dataset_names] if isinstance(dataset_names, str) else list(dataset_names)
        if not requested or any(not isinstance(name, str) or not name for name in requested) or len(set(requested)) != len(requested):
            raise ValueError('dataset_names 必须为非空、无重复的名称列表')
    names, selected = set(), []
    for raw in document['datasets']:
        if not isinstance(raw, dict):
            raise ValueError('每个数据来源必须是映射')
        source = _normalize(raw)
        if source['name'] in names:
            raise ValueError(f'重复数据来源名称：{source["name"]}')
        names.add(source['name'])
        source['_song_aliases'] = deepcopy(aliases)
        if requested is None or source['name'] in requested:
            selected.append(source)
    if requested is not None and set(requested) - names:
        raise ValueError(f'找不到数据来源：{sorted(set(requested) - names)}')
    if not selected:
        raise ValueError('没有选择任何数据来源')
    # 不访问 CSV 内容；仅确认共享路径的每个条目都显式声明了筛选条件。
    from preprocessing.adapters import dataset_paths
    seen: dict[str, list[dict[str, Any]]] = {}
    for source in selected:
        csv, _ = dataset_paths(source)
        claim_csv_source(seen, source, csv)
    return selected
