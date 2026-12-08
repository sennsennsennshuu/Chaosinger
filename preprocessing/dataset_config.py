"""通用数据来源配置：固定语言、显式身份与筛选，不根据目录或语料名字切换行为。

常规来源只声明 raw_data_dir/speaker/language。多歌手、共享 CSV、歌曲分组
均由同样的公开字段描述；任意用户的数据都走同一条读取路径。
本模块只读取配置并校验声明，不扫描 CSV、音频或创建 prepared。
"""
from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from pathlib import Path, PureWindowsPath
import json
import math
import os
import re
from typing import Any

import yaml

from basics.config import project_path
from preprocessing.loudness import LOUDNESS_DEFAULTS, loudness_options

_COMMON_FIELDS = {'name', 'source', 'speaker', 'language', 'test_prefixes', 'group',
                  'rest_tokens', 'style', 'include_regex', 'exclude_regex',
                  'channel_policy', 'auto_labeling', 'spk_id'}
_SIMPLE_FIELDS = _COMMON_FIELDS | {'raw_data_dir', 'transcriptions', 'audio_dir'}


# 两种模型宽度共用标注参数契约；此处不导入推理模块、不读取模型或词典。
# 局部覆盖只替换同名子键，列表/映射整体替换；每次返回独立深拷贝。
AUTO_LABELING_DEFAULTS = {
    "checkpoint_root": "checkpoints/vocal2midi2", "asr_engine": "qwen3", "device": "cpu",
    "minimum_seconds": .25, "target_min_seconds": 12., "maximum_seconds": 36.,
    "long_silence_seconds": 1.2, "breath_lead_seconds": .12,
    "silence_threshold_db": -50., "min_silence_hop_ms": 10., "max_sil_kept_ms": 120.,
    "asr_chunk_seconds": 12., "asr_memory_chunks": 2, "max_decode_tokens": 512,
    "min_asr_probability": .05, "min_tifa_similarity": 0., "onset_tolerance": .035,
    "game_boundary_threshold": .5, "game_boundary_radius": 2,
    "game_estimator_threshold": .2, "game_steps": [0., .25, .5, .75],
    "resume": True, "worker_timeout_seconds": 1800,
    **LOUDNESS_DEFAULTS,
}
AUTO_LABELING_BUNDLES = {
    "qwen_model_dir": "Qwen3-ASR-1.7B-dml", "tifa_model_dir": "tifa-1.0-onnx",
    "game_model_dir": "GAME-1.0.3-medium-onnx", "kashi_model_dir": "kashi-g2p-onnx",
    "pinyin_model_dir": "pinyinASR", "romaji_model_dir": "romajiASR",
}
AUTO_LABELING_EXTRA = frozenset({
    "llama_runtime_dir", "asr_context", "vocabulary_path", "vocabulary", "rmvpe_model",
    "stop_after", "dictionaries", "global_phonemes", "merged_phoneme_groups",
})


def _auto_labeling_layer(value, field):
    """先检查每一层的字段和标量，局部覆盖不能掩盖全局拼写或类型错误。"""
    if not isinstance(value, Mapping):
        raise TypeError(f"{field} 必须为显式配置映射")
    if any(not isinstance(key, str) for key in value):
        raise ValueError(f"{field} 的键必须为字符串")
    unknown = set(value) - AUTO_LABELING_DEFAULTS.keys() - AUTO_LABELING_BUNDLES.keys() - AUTO_LABELING_EXTRA
    if unknown:
        raise ValueError(f"未知 {field} 字段: {sorted(unknown)}")
    _plain_tree(value)
    try:
        json.dumps(dict(value), ensure_ascii=False, allow_nan=False)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{field} 只能包含有限且可序列化的配置值") from error
    result = deepcopy(dict(value))
    # 每层独立校验四个响度参数，局部覆盖不能隐藏全局无效bool/NaN。
    loudness_options({key: result[key] for key in LOUDNESS_DEFAULTS if key in result})
    numeric = {
        "minimum_seconds", "target_min_seconds", "maximum_seconds", "long_silence_seconds",
        "breath_lead_seconds", "silence_threshold_db", "min_silence_hop_ms", "max_sil_kept_ms",
        "asr_chunk_seconds", "min_asr_probability", "min_tifa_similarity", "onset_tolerance",
        "game_boundary_threshold", "game_estimator_threshold",
    }
    nonnegative = {"breath_lead_seconds", "onset_tolerance"}
    probabilities = {"min_asr_probability", "game_boundary_threshold", "game_estimator_threshold"}
    for key in numeric & result.keys():
        item = result[key]
        if isinstance(item, bool) or not isinstance(item, (int, float)) or not math.isfinite(item):
            raise ValueError(f"{field}.{key} 必须为有限数值，不能为布尔值")
        if key in probabilities and not 0 <= item <= 1:
            raise ValueError(f"{field}.{key} 必须在 [0,1] 内")
        if key == "silence_threshold_db" and item >= 0:
            raise ValueError(f"{field}.{key} 必须小于 0 dBFS")
        if key in nonnegative and item < 0:
            raise ValueError(f"{field}.{key} 不能为负数")
        if key not in probabilities | nonnegative | {"silence_threshold_db", "min_tifa_similarity"} and item <= 0:
            raise ValueError(f"{field}.{key} 必须为正数")
    for key in {"minimum_seconds", "target_min_seconds", "maximum_seconds"} & result.keys():
        if not .25 <= result[key] <= 36:
            raise ValueError(f"{field}.{key} 必须在 [0.25,36] 秒内")
    if "asr_chunk_seconds" in result and not 1 / 16000 <= result["asr_chunk_seconds"] <= 36:
        raise ValueError(f"{field}.asr_chunk_seconds 必须在一个16kHz采样至36秒内")
    if "min_silence_hop_ms" in result and result["min_silence_hop_ms"] > 100:
        raise ValueError(f"{field}.min_silence_hop_ms 不能超过100毫秒")
    for key in {"asr_memory_chunks", "game_boundary_radius", "max_decode_tokens", "worker_timeout_seconds"} & result.keys():
        item = result[key]
        lower = 0 if key in {"asr_memory_chunks", "game_boundary_radius"} else 1
        if type(item) is not int or item < lower:
            raise ValueError(f"{field}.{key} 必须为大于等于 {lower} 的整数")
    for key, choices in {
        "asr_engine": ("qwen3", "pinyinASR", "romajiASR"), "device": ("cpu", "dml", "gpu", "cuda"),
        "stop_after": ("slicer", "asr", "tifa", "game", "word_note_alignment", "all"),
    }.items():
        if key in result and (not isinstance(result[key], str) or result[key] not in choices):
            raise ValueError(f"{field}.{key} 不属于显式允许集合")
    if "resume" in result and type(result["resume"]) is not bool:
        raise ValueError(f"{field}.resume 必须为布尔值")
    if "game_steps" in result:
        steps = result["game_steps"]
        if not isinstance(steps, list) or not steps or any(
            isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) or not 0 <= x <= 1 for x in steps
        ) or any(b <= a for a, b in zip(steps, steps[1:])):
            raise ValueError(f"{field}.game_steps 必须是严格递增、非空的有限 [0,1] 数值列表")
    path_keys = {"checkpoint_root", "llama_runtime_dir", "vocabulary_path", "rmvpe_model", *AUTO_LABELING_BUNDLES}
    for key in path_keys & result.keys():
        raw = result[key]
        if not isinstance(raw, str) or not raw.strip() or "\x00" in raw:
            raise ValueError(f"{field}.{key} 必须为非空相对路径字符串")
        path = PureWindowsPath(raw)
        if path.drive or path.root or ".." in path.parts:
            raise ValueError(f"{field}.{key} 必须为项目内相对路径")
        result[key] = raw.replace("\\", "/")
    if "asr_context" in result and not isinstance(result["asr_context"], str):
        raise ValueError(f"{field}.asr_context 必须为字符串")
    if "vocabulary" in result and not isinstance(result["vocabulary"], (dict, list)):
        raise ValueError(f"{field}.vocabulary 必须为映射或列表")
    for key, kind in (("dictionaries", Mapping), ("global_phonemes", (list, tuple)), ("merged_phoneme_groups", (list, tuple))):
        if key in result and not isinstance(result[key], kind):
            raise ValueError(f"{field}.{key} 类型无效")
    if "dictionaries" in result:
        # 这里只校验声明；真实字典音素及SHA在统一phoneme_policy门禁中读取。
        if not result["dictionaries"]:
            raise ValueError(f"{field}.dictionaries 不能为空")
        for language, paths in result["dictionaries"].items():
            if not isinstance(language, str) or not language or any(c.isspace() or c in ":/\\\\\x00" for c in language):
                raise ValueError(f"{field}.dictionaries 语言键无效")
            paths = [paths] if isinstance(paths, str) else paths
            if not isinstance(paths, (list, tuple)) or not paths:
                raise ValueError(f"{field}.dictionaries 必须为非空相对词典路径列表")
            for path in paths:
                if not isinstance(path, str) or not path.strip() or "\x00" in path:
                    raise ValueError(f"{field}.dictionaries 词典路径无效")
                parsed = PureWindowsPath(path)
                if parsed.drive or parsed.root or ".." in parsed.parts:
                    raise ValueError(f"{field}.dictionaries 仅允许项目内相对词典路径")
    from basics.phonemes import normalize_global_phonemes, normalize_merged_phoneme_groups
    if "global_phonemes" in result:
        result["global_phonemes"] = normalize_global_phonemes(result["global_phonemes"])
    if "merged_phoneme_groups" in result:
        # 合并组与全局符号的交叉约束在完整合并结果上再检查。
        normalize_merged_phoneme_groups(result["merged_phoneme_groups"])
    if "vocabulary" in result:
        vocabulary = result["vocabulary"]
        keys = vocabulary.keys() if isinstance(vocabulary, dict) else vocabulary
        if any(not isinstance(key, str) or not key.strip() for key in keys):
            raise ValueError(f"{field}.vocabulary 音素键必须为非空字符串")
        if isinstance(vocabulary, dict) and any(type(index) is not int or index < 0 for index in vocabulary.values()):
            raise ValueError(f"{field}.vocabulary ID 必须为非负整数")
    return result


def effective_auto_labeling(global_config, local_config=None):
    """合并并严格校验完整标注选项；可供 registry/CLI/独立入口直接复用。

    global_config/local_config 是 auto_labeling 子映射，不是整个数据集文档。
    覆盖顺序为内置默认、全局、条目；所有已知键均可局部覆盖，列表整体替换。
    本函数不做模型存在性检查，也不要求加载 Qwen 时才需要的 llama_runtime_dir。

    时长单位为秒：.25 <= minimum <= target_min <= maximum <= 36；长静音 > 0，
    0 <= breath_lead < long_silence。min_silence_hop_ms 是 RMS 检测步长（默认
    10 毫秒），必须 <= 100 毫秒；max_sil_kept_ms 控制长静音边界的保留侧窗，
    必须 >= 检测步长。所有原采样仍连续覆盖，不凭此字段丢弃静音。
    ASR chunk 在 (0,36] 秒内，memory 为 >=0 的已识别文本前文块数；
    decode_tokens/timeout 为正整数，GAME radius 为 >=0 整数，steps 严格递增。
    三个概率门槛在 [0,1]，TiFA 相似度为有限代理分数，起拍容差 >=0，
    静音阈值 <0 dBFS；全部数值拒绝 NaN/Inf、布尔冒充与字符串隐式转换。
    响度默认 loudness_norm_enabled=True、target_lufs=-19、peak_ceiling_dbfs=-1、
    max_gain_db=18；开关严格bool，数值有限且目标<0、峰值上限<=0、预算>=0。
    模型目录、显式运行库/词表/RMVPE路径必须位于项目内；模型存在性、
    词典合法性和原生库 SHA 继续由 normalize_options/model_preflight 验证。
    """
    global_values = _auto_labeling_layer(global_config, "auto_labeling")
    local_values = {} if local_config is None else _auto_labeling_layer(local_config, "datasets.auto_labeling")
    options = deepcopy(AUTO_LABELING_DEFAULTS)
    options.update(global_values)
    options.update(local_values)
    if not .25 <= options["minimum_seconds"] <= options["target_min_seconds"] <= options["maximum_seconds"] <= 36.:
        raise ValueError("切片时长必须满足 0.25 <= minimum_seconds <= target_min_seconds <= maximum_seconds <= 36")
    if not 0 <= options["breath_lead_seconds"] < options["long_silence_seconds"]:
        raise ValueError("breath_lead_seconds 必须非负且小于 long_silence_seconds")
    if not options["min_silence_hop_ms"] <= min(100., options["minimum_seconds"] * 1000.):
        raise ValueError("min_silence_hop_ms 不能超过 100ms 或合法最短片长")
    if options["max_sil_kept_ms"] < options["min_silence_hop_ms"]:
        raise ValueError("max_sil_kept_ms 不能小于 min_silence_hop_ms")
    if options["asr_chunk_seconds"] > 36 or options["asr_chunk_seconds"] * 16000 < 1:
        raise ValueError("asr_chunk_seconds 必须在一个16kHz采样至36秒内")
    if "vocabulary" in options and "vocabulary_path" in options:
        raise ValueError("vocabulary 和 vocabulary_path 不能同时指定")
    if "merged_phoneme_groups" in options:
        from basics.phonemes import normalize_merged_phoneme_groups
        options["merged_phoneme_groups"] = normalize_merged_phoneme_groups(
            options["merged_phoneme_groups"], options.get("global_phonemes", ("AP", "SP")))
    root = Path(options["checkpoint_root"])
    expected_root = project_path("checkpoints/vocal2midi2")
    if not project_path(root).resolve().is_relative_to(expected_root.resolve()):
        raise ValueError("checkpoint_root 只能位于本项目 checkpoints/vocal2midi2")
    for key, suffix in AUTO_LABELING_BUNDLES.items():
        options.setdefault(key, (root / suffix).as_posix())
        if not project_path(options[key]).resolve().is_relative_to(project_path(root).resolve()):
            raise ValueError(f"模型目录越出显式 checkpoint_root: {key}")
    return options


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
    unknown = set(entry) - _SIMPLE_FIELDS
    if unknown:
        raise ValueError(f'数据来源存在未知字段：{sorted(unknown)}')
    if 'spk_id' in entry:
        sid = entry['spk_id']
        if type(sid) is not int or sid < 0:
            raise ValueError('spk_id 必须为非负整数')
    root_field = 'raw_data_dir'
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
    if "auto_labeling" in result:
        if result["auto_labeling"] is None:
            raise TypeError("datasets.auto_labeling 必须为显式配置映射")
        result["auto_labeling"] = effective_auto_labeling({}, result["auto_labeling"])
    if 'channel_policy' in result and result['channel_policy'] not in ('reject', 'mean'):
        raise ValueError('来源 channel_policy 仅支持 reject/mean，省略时沿用主配置')
    _nonempty(result['source'], 'source')
    result.setdefault('transcriptions', 'transcriptions.csv')
    result.setdefault('audio_dir', 'wavs')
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
    result['_configuration'] = {'format': 'generic_csv', 'adapter': 'csv', 'adapter_version': 3,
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
    if (not isinstance(document, dict) or type(document.get('schema_version', 3)) is not int or
            document.get('schema_version', 3) != 3 or not isinstance(document.get('datasets'), list)):
        raise ValueError('数据来源需要 datasets 列表；schema_version 只接受3或省略')
    if set(document) - {'schema_version', 'datasets', 'song_aliases', 'auto_labeling'}:
        raise ValueError('数据来源顶层只允许 datasets/song_aliases/schema_version/auto_labeling')
    global_auto = document.get("auto_labeling", {})
    # 全局字段先检查单值；跨字段约束以每条实际生效的配置为准。
    _auto_labeling_layer(global_auto, "auto_labeling")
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
        local_auto = raw.get("auto_labeling", {})
        if local_auto is None:
            raise TypeError("datasets.auto_labeling 必须为显式配置映射")
        effective = effective_auto_labeling(global_auto, local_auto)
        source = _normalize({key: value for key, value in raw.items() if key != "auto_labeling"})
        if "auto_labeling" in document or "auto_labeling" in raw:
            source["auto_labeling"] = effective
            source["_configuration"]["auto_labeling"] = deepcopy(effective)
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
