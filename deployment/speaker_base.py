"""底模身份的发布合同（对齐 v2）：使用全体训练说话人表的等权平均并落盘 base.emb。

本模块在顶层不导入 PyTorch，供零 torch 的独立 ORT 环境执行清单校验与读取。
"""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import numpy as np

from deployment.contracts import sha256_file


BASE_FILE = 'base.emb'
BASE_MIXING = 'base_complement_v1'


def validate_speaker_base_contract(manifest: dict) -> dict | None:
    """核对底模合同版本、语义、群体计数与 SHA256 清单登记。"""
    if 'speaker_base' not in manifest:
        return None
    value = manifest['speaker_base']
    if (not isinstance(value, dict)
            or type(value.get('revision')) is not int or value['revision'] != 2
            or value.get('file') != BASE_FILE
            or value.get('mixing') != BASE_MIXING
            or manifest.get('task') not in ('variance', 'acoustic')):
        raise ValueError('底模合同的版本、混合或资产名称无效')
    if (set(value) != {'revision', 'file', 'semantics', 'mixing', 'population'}
            or value.get('semantics') != 'training_speaker_mean'):
        raise ValueError('平均身份底模合同的字段或语义无效')
    population = value['population']
    if (not isinstance(population, dict)
            or set(population) != {'speaker_count', 'weighting'}
            or type(population.get('speaker_count')) is not int
            or population['speaker_count'] < 1 or population.get('weighting') != 'equal'):
        raise ValueError('平均身份必须明确记录训练说话人数量与等权定义')
    embeddings = manifest.get('speaker_embeddings', {})
    files = manifest.get('files', {})
    digest = files.get(BASE_FILE)
    if (type(embeddings.get('dimension')) is not int or embeddings['dimension'] < 1
            or embeddings.get('dtype') != 'float32_little_endian'
            or not isinstance(digest, str) or len(digest) != 64
            or any(letter not in '0123456789abcdef' for letter in digest)
            or BASE_FILE in embeddings.get('files', {}).values()):
        raise ValueError('底模向量必须单独登记 SHA、维度和精度，且不能复用歌手资产名')
    return deepcopy(value)


def read_speaker_base(directory: Path, manifest: dict) -> np.ndarray | None:
    """读回原样一维向量并校验实际路径、摘要、长度和有限性。"""
    contract = validate_speaker_base_contract(manifest)
    if contract is None:
        return None
    root = Path(directory).resolve()
    path = root / BASE_FILE
    if (not path.is_file() or path.is_symlink() or getattr(path, 'is_junction', lambda: False)()
            or path.resolve().parent != root or sha256_file(path) != manifest['files'][BASE_FILE]
            or path.stat().st_size != 4 * manifest['speaker_embeddings']['dimension']):
        raise ValueError('底模向量缺失、路径越界、长度错误或 SHA 不符')
    value = np.fromfile(path, dtype='<f4')
    if not np.isfinite(value).all():
        raise ValueError('底模向量包含非有限值')
    return value


def export_speaker_base(population_embeddings, speakers: dict[str, int], directory: Path) -> dict:
    """按全量训练说话人表等权均值写出 base.emb，并返回公开合同字段。"""
    import torch
    from deployment.speakers import _validate_source

    _validate_source(speakers, population_embeddings)
    vector = population_embeddings.detach().to(device='cpu', dtype=torch.float64).mean(dim=0).to(torch.float32)
    if not bool(torch.isfinite(vector).all()):
        raise ValueError('平均底模向量超出 float32 有限范围')
    path = Path(directory) / BASE_FILE
    if path.exists():
        raise ValueError('底模资产名与已有文件冲突，拒绝覆盖')
    array = vector.detach().cpu().numpy().astype('<f4', copy=False)
    path.write_bytes(array.tobytes())
    if not np.array_equal(np.fromfile(path, dtype='<f4'), array):
        raise RuntimeError('底模向量原字节回读不一致')
    return {
        'revision': 2,
        'file': BASE_FILE,
        'semantics': 'training_speaker_mean',
        'mixing': BASE_MIXING,
        'population': {'speaker_count': int(population_embeddings.shape[0]), 'weighting': 'equal'},
    }


def mix_speaker_embeddings(weights, embeddings, base=None) -> np.ndarray:
    """对齐 v2 的声色混合规则：总权重不足 1 时由 base.emb 补齐，大于 1 时按比例归一。"""
    coefficients = np.asarray(weights)
    vectors = np.asarray(embeddings)
    if (coefficients.dtype != np.float32 or vectors.dtype != np.float32
            or coefficients.ndim < 1 or vectors.ndim != 2 or min(vectors.shape) < 1
            or coefficients.shape[-1] != vectors.shape[0]
            or not np.isfinite(coefficients).all() or not np.isfinite(vectors).all()
            or np.any((coefficients < 0) | (coefficients > 1))):
        raise ValueError('音色混合需要有限 float32 向量与 [0, 1] 系数')
    total = coefficients.astype(np.float64).sum(axis=-1)
    if base is None:
        if np.any(total < 1.):
            raise ValueError('该声库未附带训练说话人的平均底模，需使用 100% 声线混合')
        divisor = np.ones_like(total)
    else:
        base = np.asarray(base)
        if (base.dtype != np.float32 or base.shape != (vectors.shape[1],)
                or not np.isfinite(base).all()):
            raise ValueError('传入底模必须与当前图的原向量维度一致')
        divisor = np.maximum(total, 1.)
    result = np.zeros((*coefficients.shape[:-1], vectors.shape[1]), dtype=np.float32)
    for index, vector in enumerate(vectors):
        coefficient = (coefficients[..., index].astype(np.float64) / divisor).astype(np.float32)
        result += coefficient[..., None] * vector
    if base is not None:
        result += np.maximum(1. - total, 0.).astype(np.float32)[..., None] * base
        np.copyto(result, base, where=(total == 0)[..., None])
    nonzero = np.count_nonzero(coefficients, axis=-1)
    for index, vector in enumerate(vectors):
        full = (nonzero == 1) & (coefficients[..., index] == 1)
        np.copyto(result, vector, where=full[..., None])
    if not np.isfinite(result).all():
        raise ValueError('音色混合结果超出 float32 范围')
    return result
