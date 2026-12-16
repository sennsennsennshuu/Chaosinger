"""v3 身份双射、共享音素行和公开词表元数据的统一部署门禁。

本模块仅依赖标准库及 basics.phonemes；独立 ORT 环境无需安装 PyTorch。
歌手/语言依然双射，音素则明确允许多个语言键共享同一行；
同时提供与 v2 一致的声线选择、混合与冻结导出能力（按需延迟导入 PyTorch）。
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import re

from basics.phonemes import (validate_vocabulary, vocabulary_size,
                             phoneme_metadata as core_phoneme_metadata,
                             PHONEME_METADATA_FIELDS)

TABLE_NAMES = ('vocabulary', 'speakers', 'languages')
PHONEME_METADATA_NAMES = PHONEME_METADATA_FIELDS

_ALIAS_PATTERN = re.compile(r'[A-Za-z0-9_-]+', flags=re.ASCII)
_ID_PATTERN = re.compile(r'[0-9]+', flags=re.ASCII)
_RESERVED_NAMES = {'CON', 'PRN', 'AUX', 'NUL',
                   *(f'COM{i}' for i in range(1, 10)),
                   *(f'LPT{i}' for i in range(1, 10))}


@dataclass
class SpeakerExport:
    """对齐 v2 的声线导出载荷：仅携带新权重、公开编号与运行时/冻结模式。"""

    embeddings: object
    speakers: dict[str, int]
    frozen_id: int | None
    mode: str
    # 公开别名和导出行号都可能改变，必须另存来源。混合声线不套用单人校正。
    source_ids: tuple[int | None, ...]


def validate_table(table, name, *, padding=False, global_phonemes=None):
    """身份表验证双射；音素委托唯一核心校验器，禁止部署端重新强制双射。"""
    if padding or name == 'vocabulary':
        globals_ = ('AP', 'SP') if global_phonemes is None else global_phonemes
        return dict(validate_vocabulary(table, global_phonemes=globals_))
    if (not isinstance(table, dict) or not table
            or any(not isinstance(key, str) or not key or key.strip() != key
                   or type(value) is not int for key, value in table.items())
            or sorted(table.values()) != list(range(len(table)))):
        raise ValueError(f'{name}需要非空唯一连续整数ID映射')
    return dict(table)


def phoneme_metadata(vocabulary, *, global_phonemes=None, merged_phoneme_groups=None,
                     vocab_size=None, dictionary_sha256=None):
    """导出/部署共用核心规范，保留重叠组声明供预训练到精调逐项审计。

    调用方省略合并组时，导出器可从完整 ID 表生成等价类声明；传入显式声明时，
    核心校验器必须证明它的传递闭包与所有共享行完全相同，不能仅校验部分组。
    """
    globals_ = ('AP', 'SP') if global_phonemes is None else global_phonemes
    vocabulary = validate_table(vocabulary, 'vocabulary', global_phonemes=globals_)
    if merged_phoneme_groups is None:
        classes = {}
        for key, row in vocabulary.items():
            classes.setdefault(row, []).append(key)
        merged_phoneme_groups = sorted(sorted(keys) for keys in classes.values() if len(keys) > 1)
    metadata = core_phoneme_metadata(vocabulary, globals_, merged_phoneme_groups, dictionary_sha256)
    if vocab_size is not None and (type(vocab_size) is not int or vocab_size != metadata['vocab_size']):
        raise ValueError('vocab_size与音素去重ID行数不一致')
    return metadata


def validate_deployment_tables(tables):
    """检查点与部署包使用同一组显式表元数据，未知字段不能被静默丢弃。"""
    if (not isinstance(tables, dict) or not set(TABLE_NAMES) <= tables.keys()
            or set(tables) - set(TABLE_NAMES) - set(PHONEME_METADATA_NAMES)):
        raise ValueError('tables需要完整vocabulary/speakers/languages及规范音素元数据')
    metadata = phoneme_metadata(tables['vocabulary'], **{
        name: tables[name] for name in PHONEME_METADATA_NAMES if name in tables})
    result = {name: validate_table(tables[name], name, padding=name == 'vocabulary',
                                  global_phonemes=metadata['global_phonemes']) for name in TABLE_NAMES}
    unknown = {key.split(':')[0] for key in result['vocabulary'] if ':' in key} - result['languages'].keys()
    if unknown:
        raise ValueError('vocabulary语言不属于完整languages表：' + repr(sorted(unknown)))
    return result | metadata


def _validate_source(table: dict[str, int], embeddings) -> None:
    """核对源说话人映射与 [N, H] embedding 权重，拒绝非有限值或越界。"""
    import torch
    dtypes = {torch.float16, torch.bfloat16, torch.float32, torch.float64}
    if not isinstance(table, dict) or not table:
        raise ValueError('歌手表必须是非空 dict[str, int]')
    if any(not isinstance(key, str) or not key.strip() for key in table):
        raise ValueError('歌手表的原 key 必须是非空字符串')
    if any(type(index) is not int for index in table.values()):
        raise ValueError('歌手表行号必须是整数，不能使用 bool')
    if set(table.values()) != set(range(len(table))):
        raise ValueError('歌手表行号必须唯一且连续覆盖 0..N-1')
    if not isinstance(embeddings, torch.Tensor):
        raise ValueError('embeddings 必须是 torch.Tensor')
    if embeddings.dtype not in dtypes or embeddings.layout != torch.strided:
        raise ValueError('embeddings 必须是普通 float16/bfloat16/float32/float64 张量')
    if embeddings.ndim != 2 or embeddings.shape[0] != len(table) or embeddings.shape[1] == 0:
        raise ValueError('embeddings 必须为非空二维 [N, H]，且 N 与歌手表一致')
    if embeddings.device.type == 'meta' or not torch.isfinite(embeddings).all().item():
        raise ValueError('embeddings 必须具有真实存储且不含非有限数值')


def _resolve_id(reference: str, table: dict[str, int]) -> int:
    if reference in table:
        return table[reference]
    if _ID_PATTERN.fullmatch(reference):
        index = int(reference)
        if 0 <= index < len(table):
            return index
    raise ValueError(f'未知歌手或越界 ID：{reference!r}')


def _parse_mix(expression: str, table: dict[str, int]) -> dict[int, float]:
    """按 v2/DS 规则解析声线混合比例，支持省略比例平均分配剩余权重。"""
    given: dict[int, float] = {}
    missing: list[int] = []
    seen: dict[int, None] = {}
    for component in expression.split('|'):
        if not component:
            raise ValueError('歌手选择或混合分量不能为空')
        if component in table or _ID_PATTERN.fullmatch(component):
            index, weight = _resolve_id(component, table), None
        else:
            name, separator, raw_weight = component.rpartition(':')
            if not separator:
                raise ValueError(f'未知歌手：{component!r}')
            index = _resolve_id(name, table)
            try:
                if not raw_weight or raw_weight != raw_weight.strip() or '_' in raw_weight:
                    raise ValueError
                weight = float(raw_weight)
            except ValueError:
                raise ValueError(f'无效混合比例：{raw_weight!r}') from None
            if not math.isfinite(weight) or weight < 0:
                raise ValueError('混合比例必须非负且有限')
        if index in seen:
            raise ValueError('同一混合中不能重复指定同一歌手（包括原 key 与数字 ID）')
        seen[index] = None
        if weight is None:
            missing.append(index)
        else:
            given[index] = weight
    try:
        total = math.fsum(given.values())
    except OverflowError:
        raise ValueError('混合比例总和必须有限') from None
    if missing:
        if total >= 1:
            raise ValueError('有未给比例的分量时，已给比例总和必须小于 1')
        for index in missing:
            given[index] = (1.0 - total) / len(missing)
        total = math.fsum(given.values())
    if not math.isfinite(total) or total <= 0:
        raise ValueError('混合比例总和必须有限且大于 0，不能全为零')
    return {index: given[index] / total for index in seen}


def _parse_selection(text: str, table: dict[str, int]) -> tuple[str | None, dict[int, float]]:
    if not isinstance(text, str) or not text:
        raise ValueError('歌手选择必须是非空字符串')
    alias: str | None = None
    expression = text
    if '=' in text:
        alias, expression = text.split('=', maxsplit=1)
        if not _ALIAS_PATTERN.fullmatch(alias) or alias.upper() in _RESERVED_NAMES:
            raise ValueError('公开别名必须为安全 ASCII 文件名，且不能是 Windows 保留名')
    if '|' in expression and alias is None:
        raise ValueError('混合歌手必须显式使用 PublicAlias= 指定别名')
    if alias is None:
        return None, {_resolve_id(expression, table): 1.0}
    return alias, _parse_mix(expression, table)


def build_speaker_export(
    table: dict[str, int],
    embeddings,
    export_spk: list[str] | None = None,
    freeze_spk: str | int | None = None,
) -> SpeakerExport:
    """生成可直接替换模型 speaker embedding 的独立部署权重（对齐 v2）。"""
    import torch

    _validate_source(table, embeddings)
    if export_spk is not None and not isinstance(export_spk, list):
        raise ValueError('export_spk 必须是 list[str] 或 None')
    if freeze_spk is not None and export_spk:
        raise ValueError('export_spk 与 freeze_spk 互斥')
    if freeze_spk is not None and (type(freeze_spk) is not int and not isinstance(freeze_spk, str)):
        raise ValueError('freeze_spk 必须是字符串、整数 ID 或 None')

    reverse = {index: key for key, index in table.items()}
    if freeze_spk is not None:
        if type(freeze_spk) is int:
            if not 0 <= freeze_spk < len(table):
                raise ValueError('freeze_spk 整数 ID 越界')
            selections = [(None, {freeze_spk: 1.0})]
        else:
            selections = [_parse_selection(freeze_spk, table)]
    elif export_spk:
        selections = [_parse_selection(text, table) for text in export_spk]
    else:
        # 未指定过滤时保留安全的原始声线名，不安全名称回落为 voice_0000 形式。
        selections = []
        used_folded = set()
        for index in range(len(table)):
            original = reverse[index]
            safe = (bool(_ALIAS_PATTERN.fullmatch(original))
                    and original.upper() not in _RESERVED_NAMES
                    and original.casefold() not in used_folded)
            alias = original if safe else None
            if alias is not None:
                used_folded.add(alias.casefold())
            selections.append((alias, {index: 1.0}))

    public: dict[str, int] = {}
    names: set[str] = set()
    identities: set[tuple[tuple[int, float], ...]] = set()
    rows: list = []
    source_ids = []
    with torch.no_grad():
        for row_number, (alias, mix) in enumerate(selections):
            name = alias if alias is not None else f'voice_{row_number:04d}'
            if name.casefold() in names:
                raise ValueError('公开歌手名称冲突（按 Windows 大小写不敏感规则检查）')
            identity = tuple(sorted((index, weight) for index, weight in mix.items() if weight > 0))
            if identity in identities:
                raise ValueError('不能重复导出同一歌手或相同比例的混合')
            names.add(name.casefold())
            identities.add(identity)
            source_ids.append(identity[0][0] if len(identity) == 1 else None)
            public[name] = row_number
            if len(identity) == 1:
                row = embeddings[identity[0][0]].detach().clone()
            else:
                dtype = torch.float64 if embeddings.dtype == torch.float64 else torch.float32
                indices = torch.tensor(list(mix), dtype=torch.long, device=embeddings.device)
                weights = torch.tensor(list(mix.values()), dtype=dtype, device=embeddings.device)
                weights = weights / weights.sum()
                row = (embeddings.detach().index_select(0, indices).to(dtype)
                       * weights.unsqueeze(1)).sum(dim=0).to(embeddings.dtype)
            if not torch.isfinite(row).all().item():
                raise ValueError('混合结果含 NaN/Inf 或超出 embedding dtype 的有限范围')
            rows.append(row)
    return SpeakerExport(
        embeddings=torch.stack(rows).contiguous(),
        speakers=public,
        frozen_id=0 if freeze_spk is not None else None,
        mode='frozen' if freeze_spk is not None else 'runtime_id',
        source_ids=tuple(source_ids),
    )
