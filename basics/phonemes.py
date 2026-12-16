"""v3 唯一音素键、字典策略和跨语种共享 ID 契约。

词典第一列是词条，第二列才是实际音素序列，不能把两列混成音素全集。
本模块不依赖训练、推理或预处理模型，所有路径均相对项目根目录；导入不读盘。
建表使用确定性的并查集闭包，保留所有语种键名，同时仅为等价类分配一行。
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from copy import deepcopy
import hashlib
from pathlib import Path, PureWindowsPath

DEFAULT_GLOBAL_PHONEMES = ('AP', 'SP')
DEFAULT_DICTIONARIES = {
    'zh': 'dictionaries/opencpop-extension.txt',
    'ja': 'dictionaries/dictionary-ja.txt',
    'en': 'dictionaries/dictionary-en.txt',
    'ko': 'dictionaries/dictionary-ko.txt',
    'nan': 'dictionaries/dictionary-zh-nan-tw.txt',
    'yue': 'dictionaries/dictionary-yue.txt',
}
TABLE_NAMES = ('vocabulary', 'speakers', 'languages')
PHONEME_METADATA_FIELDS = ('vocab_size', 'global_phonemes', 'merged_phoneme_groups', 'dictionary_sha256')


def _symbol(value, *, language=False):
    """拒绝空白、命名空间分隔符和 Padding 变体，不悄悄改音素大小写。"""
    if (not isinstance(value, str) or not value or value != value.strip()
            or any(c.isspace() or c in ':/\\\x00' for c in value)
            or value.casefold() == '<pad>' or value in ('.', '..')):
        raise ValueError(('language' if language else 'phone') + ' 必须是非空无前缀合法符号: ' + repr(value))
    return value


def normalize_global_phonemes(global_phonemes=DEFAULT_GLOBAL_PHONEMES):
    """AP/SP 是不可删除的全局保留音素；其它显式全局符号也必须使用裸键。"""
    if isinstance(global_phonemes, (str, bytes, Mapping)) or not isinstance(global_phonemes, Iterable):
        raise ValueError('global_phonemes 必须为音素列表')
    values = [_symbol(p) for p in global_phonemes]
    if len(values) != len(set(values)) or not set(DEFAULT_GLOBAL_PHONEMES) <= set(values):
        raise ValueError('global_phonemes 必须无重复且至少包含 AP/SP')
    return sorted(values)


def resolve_phoneme_key(language: str, phone: str, global_phonemes=DEFAULT_GLOBAL_PHONEMES) -> str:
    """音素转唯一键；支持句内 lang/phone（或 lang:phone）混语种前缀，全局符号禁止带前缀。"""
    _symbol(language, language=True)
    globals_ = normalize_global_phonemes(global_phonemes)
    if isinstance(phone, str) and ('/' in phone or ':' in phone):
        key = normalize_phoneme_key(phone)
        _, bare = key.split(':')
        if bare in globals_:
            raise ValueError('全局音素禁止带语种前缀: ' + repr(phone))
        return key
    _symbol(phone)
    return phone if phone in globals_ else f'{language}:{phone}'


def normalize_phoneme_key(key):
    """共享组兼容 DiffSinger lang/phone 与 v3 lang:phone，两者禁止混用。"""
    if not isinstance(key, str) or key != key.strip():
        raise ValueError('合并音素键必须为 lang:phone 或 lang/phone')
    if key.count(':') + key.count('/') != 1:
        raise ValueError('合并音素键必须恰好包含一个 lang:phone 命名空间: ' + repr(key))
    language, phone = key.replace('/', ':').split(':')
    return f'{_symbol(language, language=True)}:{_symbol(phone)}'


def normalize_merged_phoneme_groups(groups=(), global_phonemes=DEFAULT_GLOBAL_PHONEMES):
    """保留重叠组供审计，排序去除重复声明；传递合并由建表并查集执行。"""
    globals_ = set(normalize_global_phonemes(global_phonemes))
    if not isinstance(groups, (list, tuple)):
        raise ValueError('merged_phoneme_groups 必须为分组列表')
    result = []
    for group in groups:
        if not isinstance(group, (list, tuple)) or len(group) < 2:
            raise ValueError('每个 merged_phoneme_groups 组至少含两个不同音素键')
        keys = [normalize_phoneme_key(k) for k in group]
        if len(keys) != len(set(keys)):
            raise ValueError('合并音素组内重复键，不能当作两个成员')
        if any(k.split(':')[1] in globals_ for k in keys):
            raise ValueError('global_phonemes 禁止混入带语种前缀的合并组')
        result.append(tuple(sorted(keys)))
    return [list(g) for g in sorted(set(result))]


def _inventories(phonemes_by_language):
    """复制显式合法音素全集，禁止字符串被误当字符列表或空语言悄悄通过。"""
    if not isinstance(phonemes_by_language, Mapping) or not phonemes_by_language:
        raise ValueError('phonemes_by_language 必须为非空语言到合法音素集合的映射')
    result = {}
    for language, phones in phonemes_by_language.items():
        _symbol(language, language=True)
        if isinstance(phones, (str, bytes, Mapping)) or not isinstance(phones, Iterable):
            raise ValueError('合法音素集合必须为逐音素序列: ' + language)
        values = {_symbol(p) for p in phones}
        if not values:
            raise ValueError('词典不能提供空音素集合: ' + language)
        result[language] = values
    return result


def _dictionary_files(dictionaries):
    """每种语言可配置一个词典或显式扩展词典列表，路径只允许项目内相对路径。"""
    if not isinstance(dictionaries, Mapping) or not dictionaries:
        raise ValueError('dictionaries 必须为非空语言到相对词典路径映射')
    result = {}
    for language, files in dictionaries.items():
        _symbol(language, language=True)
        files = [files] if isinstance(files, str) else files
        if not isinstance(files, (tuple, list)) or not files:
            raise ValueError('词典必须为相对路径或非空相对路径列表: ' + language)
        paths = []
        for name in files:
            if not isinstance(name, str) or not name.strip():
                raise ValueError('词典路径必须为非空相对路径')
            path = Path(name)
            if path.is_absolute() or PureWindowsPath(name).drive or '..' in path.parts or '\\' in name:
                raise ValueError('词典必须使用项目内正斜杠相对路径: ' + name)
            if not path.is_file() or path.is_symlink() or any(p.is_symlink() or p.is_junction() for p in path.parents):
                raise ValueError('词典不存在或路径包含链接: ' + name)
            paths.append(path.as_posix())
        if len(paths) != len(set(paths)):
            raise ValueError('扩展词典路径重复: ' + language)
        result[language] = sorted(paths)
    return dict(sorted(result.items()))


def load_dictionary_phonemes(dictionaries=DEFAULT_DICTIONARIES):
    """按真实 TSV 格式读取第二列；非法行立即阻断，不尝试猜测 JSON/CSV 格式。"""
    files = _dictionary_files(dictionaries)
    result = {}
    for language, paths in files.items():
        phones = set()
        for name in paths:
            for number, raw in enumerate(Path(name).read_text(encoding='utf-8-sig').splitlines(), 1):
                if not raw.strip() or raw.lstrip().startswith('#'):
                    continue
                columns = raw.split('\t')
                if len(columns) != 2 or not columns[0].strip() or not columns[1].strip():
                    raise ValueError(f'词典格式错误 {name}:{number}，必须为词条 TAB 音素序列')
                for phone in columns[1].split():
                    phones.add(_symbol(phone))
        if not phones:
            raise ValueError('词典音素集合为空: ' + language)
        result[language] = phones
    return result


def _validate_group_inventory(groups, inventories, globals_):
    """验证组中每个真实字典成员；裸全局符号和不存在的语言/音素均不可伪造。"""
    for group in groups:
        for key in group:
            language, phone = key.split(':')
            if language not in inventories or phone not in inventories[language]:
                raise ValueError('合并音素不在对应语种合法词典中: ' + key)
            if phone in globals_:
                raise ValueError('全局音素不能加入带前缀合并组: ' + key)


def normalize_phoneme_policy(policy: Mapping | None = None) -> dict:
    """规范化注册配置并读真实词典；返回可 JSON 序列化且绑定词典内容 SHA 的策略。

    调用者可传 dataset 配置整棵树；这里只提取 dictionaries/global_phonemes/
    merged_phoneme_groups。扩展词典通过 dictionaries[language] 路径列表显式纳入。
    词表缓存不能仅绑定配置文本，词典内容变化也必须使 registry 摘要失效。
    """
    if policy is None:
        policy = {}
    if not isinstance(policy, Mapping):
        raise ValueError('phoneme policy 必须为显式映射')
    files = _dictionary_files(policy.get('dictionaries', DEFAULT_DICTIONARIES))
    globals_ = normalize_global_phonemes(policy.get('global_phonemes', DEFAULT_GLOBAL_PHONEMES))
    groups = normalize_merged_phoneme_groups(policy.get('merged_phoneme_groups', ()), globals_)
    inventories = load_dictionary_phonemes(files)
    _validate_group_inventory(groups, inventories, globals_)
    return {'dictionaries': files, 'global_phonemes': globals_, 'merged_phoneme_groups': groups,
            'phonemes_by_language': {k: sorted(v) for k, v in inventories.items()},
            'dictionary_sha256': {name: hashlib.sha256(Path(name).read_bytes()).hexdigest()
                                  for paths in files.values() for name in paths}}


# 对接方可按动作选用 normalize/validate 名称；二者都执行真实字典硬校验。
validate_phoneme_policy = normalize_phoneme_policy
normalize_policy = normalize_phoneme_policy
validate_policy = validate_phoneme_policy


def _components(keys, groups):
    """路径压缩并查集；根使用字典序最小键，输入/组顺序不影响任何 ID。"""
    parent = {k: k for k in keys}
    def find(key):
        while parent[key] != key:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key
    for group in groups:
        if any(k not in parent for k in group):
            raise ValueError('合并音素组键不在完整词表合法集合: ' + repr(group))
        roots = sorted({find(k) for k in group})
        for root in roots[1:]:
            parent[root] = roots[0]
    return {k: find(k) for k in parent}


def build_vocabulary(phonemes_by_language, global_phonemes=DEFAULT_GLOBAL_PHONEMES,
                     merged_phoneme_groups=()) -> dict[str, int]:
    """从完整合法全集建表，不能先按 --limit 或精调子集裁剪再重编号。"""
    inventories = _inventories(phonemes_by_language)
    globals_ = normalize_global_phonemes(global_phonemes)
    groups = normalize_merged_phoneme_groups(merged_phoneme_groups, globals_)
    _validate_group_inventory(groups, inventories, globals_)
    keys = set(globals_) | {resolve_phoneme_key(lang, phone, globals_)
                             for lang, phones in inventories.items() for phone in phones}
    components = _components(keys, groups)
    rows = {root: i + 1 for i, root in enumerate(sorted(set(components.values())))}
    vocabulary = {'<pad>': 0, **{key: rows[components[key]] for key in sorted(keys)}}
    return validate_vocabulary(vocabulary, globals_, groups)


def validate_vocabulary(vocabulary, global_phonemes=DEFAULT_GLOBAL_PHONEMES,
                        merged_phoneme_groups=None) -> dict[str, int]:
    """校验全局/命名空间、独占 Padding 与去重 ID 稠密性，返回独立普通字典。

    传入 groups 时还验证共享行恰为声明的传递闭包；省略 groups 只做结构校验，
    方便模型入口单独校验词表。全局音素永远不得与任何其它键共享 ID。
    """
    globals_ = normalize_global_phonemes(global_phonemes)
    if not isinstance(vocabulary, Mapping) or not vocabulary:
        raise ValueError('vocabulary 必须为完整显式非空映射')
    result = dict(vocabulary)
    if any(not isinstance(k, str) or type(v) is not int or v < 0 for k, v in result.items()):
        raise ValueError('vocabulary 必须为合法键到非负整数 ID 的映射，禁止 bool')
    if result.get('<pad>') != 0 or any(v == 0 for k, v in result.items() if k != '<pad>'):
        raise ValueError('vocabulary 必须由唯一 <pad> 独占整数 0')
    ids = set(result.values())
    if len(ids) < 2 or sorted(ids) != list(range(len(ids))):
        raise ValueError('vocabulary 去重 ID 必须为从 0 开始的稠密连续整数')
    if not set(globals_) <= result.keys():
        raise ValueError('vocabulary 缺少完整 global_phonemes（至少 AP/SP）')
    for key in result:
        if key == '<pad>' or key in globals_:
            continue
        if normalize_phoneme_key(key) != key or key.split(':')[1] in globals_:
            raise ValueError('非全局词表键必须规范为 lang:phone，禁止全局带前缀: ' + key)
    for phone in globals_:
        if sum(v == result[phone] for v in result.values()) != 1:
            raise ValueError('全局音素必须独占共享于所有语种的正 ID: ' + phone)
    if merged_phoneme_groups is not None:
        groups = normalize_merged_phoneme_groups(merged_phoneme_groups, globals_)
        components = _components(set(result) - {'<pad>'}, groups)
        roots_to_id, id_to_root = {}, {}
        for key, root in components.items():
            row = result[key]
            if root in roots_to_id and roots_to_id[root] != row:
                raise ValueError('合并音素组传递闭包没有共享同一个 ID: ' + key)
            if row in id_to_root and id_to_root[row] != root:
                raise ValueError('词表共享 ID 未由 merged_phoneme_groups 声明: ' + key)
            roots_to_id[root], id_to_root[row] = row, root
    return result


def vocabulary_size(vocabulary: Mapping[str, int]) -> int:
    """Embedding 行数是去重 ID 数；拒绝无效数值及空洞，不能用键数分配死行。"""
    if not isinstance(vocabulary, Mapping) or not vocabulary or any(type(v) is not int or v < 0 for v in vocabulary.values()):
        raise ValueError('vocabulary_size 需要非空整数 ID 映射')
    ids = set(vocabulary.values())
    if vocabulary.get('<pad>') != 0 or sorted(ids) != list(range(len(ids))):
        raise ValueError('vocabulary_size 需要 <pad>=0 且去重 ID 稠密连续')
    if any(v == 0 for k, v in vocabulary.items() if k != '<pad>') or len(ids) < 2:
        raise ValueError('vocabulary_size 需要独占 Padding 和至少一个正 ID')
    return len(ids)


def phoneme_metadata(vocabulary, global_phonemes=DEFAULT_GLOBAL_PHONEMES,
                     merged_phoneme_groups=(), dictionary_sha256=None) -> dict:
    """供 tables/manifest/部署包共用的可审计 JSON 元数据，不把元数据伪装成映射表。"""
    globals_ = normalize_global_phonemes(global_phonemes)
    groups = normalize_merged_phoneme_groups(merged_phoneme_groups, globals_)
    validate_vocabulary(vocabulary, globals_, groups)
    identities = {} if dictionary_sha256 is None else dictionary_sha256
    if (not isinstance(identities, Mapping) or any(
            not isinstance(k, str) or Path(k).is_absolute() or PureWindowsPath(k).drive
            or '..' in Path(k).parts or not isinstance(v, str) or len(v) != 64
            or any(c not in '0123456789abcdef' for c in v) for k, v in identities.items())):
        raise ValueError('dictionary_sha256 必须为项目相对路径到小写 SHA256 的映射')
    return {'vocab_size': vocabulary_size(vocabulary), 'global_phonemes': globals_,
            'merged_phoneme_groups': deepcopy(groups), 'dictionary_sha256': dict(sorted(identities.items()))}
