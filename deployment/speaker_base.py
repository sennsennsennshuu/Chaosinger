"""底模身份的发布合同：新版使用完整训练说话人表的等权平均，旧学习型合同只读兼容。"""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import numpy as np
import torch

from deployment.native import sha256_file


BASE_FILE = 'base.emb'
BASE_MIXING = 'base_complement_v1'


def validate_speaker_base_contract(manifest: dict) -> dict | None:
    """缺键保持旧包；声明后必须完整、版本明确且资产受原清单SHA保护。"""
    if 'speaker_base' not in manifest:
        return None
    value = manifest['speaker_base']
    if (not isinstance(value, dict)
            or type(value.get('revision')) is not int or value['revision'] not in (1, 2)
            or value.get('file') != BASE_FILE
            or value.get('mixing') != BASE_MIXING
            or manifest.get('task') not in ('variance', 'acoustic')):
        raise ValueError('底模合同的版本、语义或资产名无效')
    if value['revision'] == 1:
        if (set(value) != {'revision', 'file', 'semantics', 'mixing', 'training'}
                or value.get('semantics') != 'shared_neutral'):
            raise ValueError('历史学习型底模合同的字段或语义无效')
        trained = value['training']
        if (not isinstance(trained, dict) or set(trained) != {'base_records', 'interpolation_records'}
                or any(type(count) is not int or count < 1 for count in trained.values())):
            raise ValueError('历史学习型底模必须记录真实训练曝光')
    else:
        if (set(value) != {'revision', 'file', 'semantics', 'mixing', 'population'}
                or value.get('semantics') != 'training_speaker_mean'):
            raise ValueError('平均身份底模合同的字段或语义无效')
        population = value['population']
        if (not isinstance(population, dict)
                or set(population) != {'speaker_count', 'weighting'}
                or type(population.get('speaker_count')) is not int
                or population['speaker_count'] < 1 or population.get('weighting') != 'equal'):
            raise ValueError('平均身份必须声明完整训练说话人数与等权规则')
    embeddings = manifest.get('speaker_embeddings', {})
    files = manifest.get('files', {})
    digest = files.get(BASE_FILE)
    if (type(embeddings.get('dimension')) is not int or embeddings['dimension'] < 1
            or embeddings.get('dtype') != 'float32_little_endian'
            or not isinstance(digest, str) or len(digest) != 64
            or any(letter not in '0123456789abcdef' for letter in digest)
            or BASE_FILE in embeddings.get('files', {}).values()):
        raise ValueError('底模向量必须独立登记SHA、维数和精度，不能复用歌手资产名')
    return deepcopy(value)


def read_speaker_base(directory: Path, manifest: dict) -> np.ndarray | None:
    """载入原精度一维向量；校验实际路径、摘要、长度和有限性。"""
    contract = validate_speaker_base_contract(manifest)
    if contract is None:
        return None
    root = Path(directory).resolve()
    path = root / BASE_FILE
    if (not path.is_file() or path.is_symlink() or path.is_junction()
            or path.resolve().parent != root or sha256_file(path) != manifest['files'][BASE_FILE]
            or path.stat().st_size != 4 * manifest['speaker_embeddings']['dimension']):
        raise ValueError('底模向量缺失、路径越界、长度错误或SHA不符')
    value = np.fromfile(path, dtype='<f4')
    # 算术均值可以合法为零（例如两个相反向量），不能混同于旧学习型参数未更新。
    if not np.isfinite(value).all() or (contract['revision'] == 1 and not np.any(value != 0)):
        raise ValueError('底模向量必须有限；历史学习型底模不能发布初始化零向量')
    return value


def export_speaker_base(model, payload: dict, directory: Path, *, population_embeddings=None) -> dict | None:
    """从完整训练表导出等权身份，不新增训练任务，也不借用产品公开子集。

    调用方必须在选择/混合/冻结产品声线之前保存全表。显式传入该表时，历史
    PT也能发布新版平均身份，原模型和ONNX参数无需改写；省略时兼容旧版本1。
    """
    revision = model.config.model.speaker_base_revision
    if type(revision) is not int or revision not in (0, 1, 2):
        raise ValueError('不支持的底模身份版本')
    if population_embeddings is None and revision == 0:
        return None
    if type(payload.get('step')) is not int or payload['step'] < 1:
        raise ValueError('不能从未完成更新的初始化权重发布底模身份')
    if population_embeddings is not None or revision == 2:
        from deployment.speakers import _validate_source
        source = model.speaker.weight if population_embeddings is None else population_embeddings
        _validate_source(payload.get('speakers'), source)
        if source.shape[1] != model.speaker.embedding_dim:
            raise ValueError('完整训练说话人表的身份维数与当前模型不符')
        # 按完整来源表逐说话人等权，而不是按录音条数加权。双精度只用于小向量
        # 的归约，发布及推理仍是float32，不改变主干的精度或ONNX公开接口。
        vector = source.detach().to(device='cpu', dtype=torch.float64).mean(dim=0).to(torch.float32)
        if not bool(torch.isfinite(vector).all()):
            raise ValueError('平均身份无法以有限float32发布')
        contract = {'revision': 2, 'file': BASE_FILE, 'semantics': 'training_speaker_mean',
                    'mixing': BASE_MIXING,
                    'population': {'speaker_count': source.shape[0], 'weighting': 'equal'}}
    else:
        exposure = payload.get('exposure', {})
        counts = {name: exposure.get('speaker_' + name) for name in ('base_records', 'interpolation_records')}
        if any(type(count) is not int or count < 1 for count in counts.values()):
            raise ValueError('历史学习型底模尚未完成中立端点和中间条件训练')
        vector = getattr(model, 'speaker_base', None)
        if (not isinstance(vector, torch.Tensor) or vector.ndim != 1
                or vector.shape != (model.speaker.embedding_dim,) or not vector.is_floating_point()
                or not bool(torch.isfinite(vector).all()) or not bool(torch.any(vector != 0))):
            raise ValueError('模型不含已更新的有限底模参数，不能导出初始化占位')
        contract = {'revision': 1, 'file': BASE_FILE, 'semantics': 'shared_neutral',
                    'mixing': BASE_MIXING, 'training': counts}
    path = Path(directory) / BASE_FILE
    if path.exists():
        raise ValueError('底模资产名与声线文件冲突，拒绝覆盖')
    array = vector.detach().cpu().numpy().astype('<f4', copy=False)
    path.write_bytes(array.tobytes())
    if not np.array_equal(np.fromfile(path, dtype='<f4'), array):
        raise RuntimeError('底模向量原字节回读不一致')
    return contract


def mix_speaker_embeddings(weights, embeddings, base=None) -> np.ndarray:
    """Python消费侧复用的组合规则；支持任意前置轴，末轴为声线。

    新合同在总量不足1时补中立身份，超过1时以目标声线相对比例封顶。
    旧包没有中立向量：低总量失败，满总量保留原独立系数加法行为。
    """
    coefficients = np.asarray(weights)
    vectors = np.asarray(embeddings)
    if (coefficients.dtype != np.float32 or vectors.dtype != np.float32
            or coefficients.ndim < 1 or vectors.ndim != 2 or min(vectors.shape) < 1
            or coefficients.shape[-1] != vectors.shape[0]
            or not np.isfinite(coefficients).all() or not np.isfinite(vectors).all()
            or np.any((coefficients < 0) | (coefficients > 1))):
        raise ValueError('音色组合要求有限float32向量及逐轴[0,1]系数')
    total = coefficients.astype(np.float64).sum(axis=-1)
    if base is None:
        if np.any(total < 1.):
            raise ValueError('声库尚未包含完整训练说话人的平均身份，请使用100%或更新声库')
        divisor = np.ones_like(total)
    else:
        base = np.asarray(base)
        if (base.dtype != np.float32 or base.shape != (vectors.shape[1],)
                or not np.isfinite(base).all()):
            raise ValueError('中立底模必须与当前图的原精度身份维数一致')
        divisor = np.maximum(total, 1.)
    result = np.zeros((*coefficients.shape[:-1], vectors.shape[1]), dtype=np.float32)
    # 固定声线顺序累加，one-hot的100%不经过矩阵乘或额外重标度。
    for index, vector in enumerate(vectors):
        coefficient = (coefficients[..., index].astype(np.float64) / divisor).astype(np.float32)
        result += coefficient[..., None] * vector
    if base is not None:
        result += np.maximum(1. - total, 0.).astype(np.float32)[..., None] * base
        np.copyto(result, base, where=(total == 0)[..., None])
    # 100%端点直接回填原位模式；避免0+(-0)等无意义运算改变已有满身份向量。
    nonzero = np.count_nonzero(coefficients, axis=-1)
    for index, vector in enumerate(vectors):
        full = (nonzero == 1) & (coefficients[..., index] == 1)
        np.copyto(result, vector, where=full[..., None])
    if not np.isfinite(result).all():
        raise ValueError('音色向量组合超出float32范围')
    return result
