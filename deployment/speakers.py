"""为部署副本选择、混合或冻结歌手，不修改训练权重或公开来源映射。

本模块只计算内存中的 ``[K, H]`` embedding。调用方负责替换部署模型的
speaker embedding，并按返回的连续编号发布；不在这里保存模型或写 .emb。
公开 .emb 保存单行 float32 向量的原始连续字节，没有额外文件头。
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import re

import torch
from torch import Tensor


__all__ = ['SpeakerExport', 'build_speaker_export', 'validate_acoustic_identity_manifest']


def validate_acoustic_identity_manifest(manifest: dict) -> int:
    """严格区分旧身份入口和共享直达身份，防止新版图被旧接口静默加载。

    旧包没有此字段时仍为版本0；版本1必须使用acoustic.v3，并声明同一
    .emb表覆盖编码、发声器条件以及实际启用的Flow。这里不接受bool、
    未知版本或缺失分支声明，避免正确形状掩盖错误的身份接线。
    """
    revision = manifest.get('acoustic_identity_revision', 0)
    if type(revision) is not int or revision not in (0, 1, 2):
        raise ValueError('声学身份版本必须为整数0、1或2')
    interface = manifest.get('interface')
    if manifest.get('task') != 'acoustic' or interface != 'chaosinger.v2.onnx.acoustic.v4':
        raise ValueError('新正式声库只接受Acoustic v4独立声区接口')
    from basics.controls import require_registration_compatible
    require_registration_compatible(manifest.get('controls', {}).get('registration_control'))
    if revision == 0:
        return revision
    embeddings = manifest.get('speaker_embeddings', {})
    expected = (['encoder', 'acoustic'] + (['phonator_film'] if revision == 2 else [])
                + (['flow'] if manifest.get('flow_steps', 0) else []))
    if embeddings.get('shared_injections') != expected:
        raise ValueError('同一embedding必须覆盖当前图的全部身份注入分支')
    norm = manifest.get('identity_normalization')
    if revision == 2:
        if (not isinstance(norm, dict) or set(norm) != {'kind', 'layers', 'scale', 'embedding'}
                or norm['kind'] != 'bounded_post_rms_film_v1' or type(norm['layers']) is not int
                or norm['layers'] < 1 or type(norm['scale']) not in (int, float) or norm['scale'] != .25
                or norm['embedding'] != 'same_speaker_table'):
            raise ValueError('逐层身份归一化必须声明实际层数、有界幅度与同一歌手表')
    elif norm is not None:
        raise ValueError('旧声学身份版本不能声明逐层归一化')
    if (manifest.get('speaker_mode') == 'frozen'
            and (type(manifest.get('frozen_speaker_id')) is not int
                 or manifest['frozen_speaker_id'] != 0 or len(manifest.get('speakers', {})) != 1
                 or 'speaker_id' in manifest.get('inputs', []))):
        raise ValueError('冻结身份必须重编号为唯一的第0行且移除speaker_id输入')
    if (manifest.get('speaker_mode') == 'runtime_id'
            and (manifest.get('frozen_speaker_id') is not None
                 or 'speaker_id' not in manifest.get('inputs', []))):
        raise ValueError('运行时身份必须保留同一speaker_id输入且不能声明冻结行')
    if manifest.get('speaker_mode') not in ('frozen', 'runtime_id'):
        raise ValueError('共享声学身份缺少明确的冻结或运行时模式')
    return revision

_ALIAS_PATTERN = re.compile(r'[A-Za-z0-9_-]+', flags=re.ASCII)
_ID_PATTERN = re.compile(r'[0-9]+', flags=re.ASCII)
_RESERVED_NAMES = {'CON', 'PRN', 'AUX', 'NUL',
                   *(f'COM{i}' for i in range(1, 10)),
                   *(f'LPT{i}' for i in range(1, 10))}
_DTYPES = {torch.float16, torch.bfloat16, torch.float32, torch.float64}


@dataclass
class SpeakerExport:
    """公开部署结果：只携带新权重、新编号和模式，不携带原身份对应关系。

    ``embeddings`` 保留输入的 dtype/device，拥有独立、连续且脱离梯度的存储。
    ``speakers`` 的值恰好为 0..K-1，键为中性名称或用户显式指定的安全别名。
    动态选择的 ``mode`` 为 ``runtime_id``、``frozen_id`` 为 None；冻结时
    ``mode`` 为 ``frozen``，只返回一行且 ``frozen_id`` 恒为 0。
    """

    embeddings: torch.Tensor
    speakers: dict[str, int]
    frozen_id: int | None
    mode: str


def _validate_source(table: dict[str, int], embeddings: Tensor) -> None:
    """拒绝损坏的完整来源表，即便坏行没有被选择也不能静默通过。"""
    if not isinstance(table, dict) or not table:
        raise ValueError('歌手表必须是非空 dict[str, int]')
    if any(not isinstance(key, str) or not key.strip() for key in table):
        raise ValueError('歌手表的原 key 必须是非空字符串')
    # bool 是 int 的子类，必须单独排除，避免 True 被误当作第 1 行。
    if any(type(index) is not int for index in table.values()):
        raise ValueError('歌手表行号必须是整数，不能使用 bool')
    if set(table.values()) != set(range(len(table))):
        raise ValueError('歌手表行号必须唯一且连续覆盖 0..N-1')
    if not isinstance(embeddings, Tensor):
        raise ValueError('embeddings 必须是 torch.Tensor')
    if embeddings.dtype not in _DTYPES or embeddings.layout != torch.strided:
        raise ValueError('embeddings 必须是普通 float16/bfloat16/float32/float64 张量')
    if embeddings.ndim != 2 or embeddings.shape[0] != len(table) or embeddings.shape[1] == 0:
        raise ValueError('embeddings 必须为非空二维 [N, H]，且 N 与歌手表一致')
    if embeddings.device.type == 'meta' or not torch.isfinite(embeddings).all().item():
        raise ValueError('embeddings 必须有真实存储，且所有数值有限')


def _resolve_id(reference: str, table: dict[str, int]) -> int:
    """原 key 优先于数字 ID，因此数字形式的真实 key 也不会误选别的行。"""
    if reference in table:
        return table[reference]
    if _ID_PATTERN.fullmatch(reference):
        index = int(reference)
        if 0 <= index < len(table):
            return index
    raise ValueError(f'未知歌手或越界 ID：{reference!r}')


def _parse_mix(expression: str, table: dict[str, int]) -> dict[int, float]:
    """按 DS 的剩余平均/全给归一规则解析，并按真实行号检查重复分量。"""
    given: dict[int, float] = {}
    missing: list[int] = []
    # dict 保留表达式顺序，同时用于按真实行号去重。
    seen: dict[int, None] = {}
    for component in expression.split('|'):
        if not component:
            raise ValueError('歌手选择或混合分量不能为空')
        # STD:namespace:name 等完整 key 必须先精确命中；最后一个冒号才可能是比例。
        if component in table or _ID_PATTERN.fullmatch(component):
            index, weight = _resolve_id(component, table), None
        else:
            name, separator, raw_weight = component.rpartition(':')
            if not separator:
                raise ValueError(f'未知歌手：{component!r}')
            index = _resolve_id(name, table)
            try:
                # 不接受 float() 宽容处理的空白和下划线，避免错写参数悄悄生效。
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

    # 使用稳定求和；超出双精度有限范围的总和也按无效输入处理。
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
    # 恢复表达式顺序，保证乘加顺序与用户写入顺序一致，便于数值审计。
    normalized = {index: given[index] / total for index in seen}
    return normalized


def _parse_selection(text: str, table: dict[str, int]) -> tuple[str | None, dict[int, float]]:
    """显式别名只允许安全 ASCII 文件名，未写别名时由输出行号生成名称。"""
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
        # 无别名参数的合同只有“完整原 key / 数字 ID”。不能将拼错的带冒号
        # key 静默降级成单分量比例；带比例的表达式须明确写在 Alias= 之后。
        return None, {_resolve_id(expression, table): 1.0}
    return alias, _parse_mix(expression, table)


@torch.no_grad()
def build_speaker_export(
    table: dict[str, int],
    embeddings: Tensor,
    export_spk: list[str] | None = None,
    freeze_spk: str | int | None = None,
) -> SpeakerExport:
    """生成可直接替换模型 speaker embedding 的独立部署权重。

    参数：
        table：私有原 key 到 checkpoint embedding 行号的连续一一映射。
        embeddings：完整、有限的浮点 [N, H] 权重；本函数从不原地修改它。
        export_spk：None 或空列表表示复制全部行；非空列表按参数顺序输出。
            可写原 key、数字 ID、PublicAlias=原key，或带显式别名的混合：
            PublicAlias=原key:比例|另一key:比例。比例可省略，规则同 DS。
        freeze_spk：与非空 export_spk 互斥；支持同样的字符串语法，也支持
            整数 ID。只导出一行，固定行号为 0，不保留 checkpoint 的原行号。

    返回：仅含公开名称的 SpeakerExport。默认/无别名时使用 voice_0000 等
        按新行号产生的中性名称；不会自动公开原 dataset key 或来源映射。
        同一输出内拒绝大小写不敏感的名称冲突、重复选择及等价的重复混合。

    数值：普通选择逐位复制；混合在至少 float32 精度下归一权重并乘加，
        float64 输入保持 float64 精度，最后恢复原 dtype/device。允许合法的
        零 embedding 向量，但全零比例、非有限权重或非有限结果一律拒绝。
    """
    _validate_source(table, embeddings)
    if export_spk is not None and not isinstance(export_spk, list):
        raise ValueError('export_spk 必须是 list[str] 或 None')
    if freeze_spk is not None and export_spk:
        raise ValueError('export_spk 与 freeze_spk 互斥')
    if freeze_spk is not None and (type(freeze_spk) is not int and not isinstance(freeze_spk, str)):
        raise ValueError('freeze_spk 必须是字符串、整数 ID 或 None')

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
        # 按 embedding 原行号复制，而不是按字典插入顺序重排。
        selections = [(None, {index: 1.0}) for index in range(len(table))]

    public: dict[str, int] = {}
    names: set[str] = set()
    identities: set[tuple[tuple[int, float], ...]] = set()
    rows: list[Tensor] = []
    for row_number, (alias, mix) in enumerate(selections):
        name = alias if alias is not None else f'voice_{row_number:04d}'
        if name.casefold() in names:
            raise ValueError('公开歌手名称冲突（按 Windows 大小写不敏感规则检查）')
        # 零权重不会构成新身份；重排分量或只换别名也不能复制同一选择。
        identity = tuple(sorted((index, weight) for index, weight in mix.items() if weight > 0))
        if identity in identities:
            raise ValueError('不能重复导出同一歌手或相同比例的混合')
        names.add(name.casefold())
        identities.add(identity)
        public[name] = row_number

        if len(identity) == 1:
            # 单行路径不做浮点运算，保证默认、选择及冻结都能逐位保持权重。
            row = embeddings[identity[0][0]].detach().clone()
        else:
            dtype = torch.float64 if embeddings.dtype == torch.float64 else torch.float32
            indices = torch.tensor(list(mix), dtype=torch.long, device=embeddings.device)
            weights = torch.tensor(list(mix.values()), dtype=dtype, device=embeddings.device)
            # DS exporter 会在张量精度下再次归一化；此处采用相同乘加形式。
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
    )
