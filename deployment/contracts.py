"""v3 部署包的路径、摘要与版本门禁；此文件不导入 PyTorch，供独立 ORT 环境复用。"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path, PurePosixPath, PureWindowsPath
import re

ROOT = Path(__file__).resolve().parents[1]
INTERFACE = 'chaosinger.v3.onnx.v1'
# 零torch ORT解释器也必须验证同一冻结v1状态合同；此摘要由共享contract()生成，
# 不包含另一套物理编码实现。单元测试核对摘要，合同变化必须升级接口后重新发布。
CONTRACT_SHA256_V1 = '0a40d7e30f374f0176497172606ea2ca9911a00ca00cd0820d0f9224ca9e9fbb'


def canonical_hash(value):
    """与训练契约相同的 UTF-8、排序紧凑 JSON，不依赖平台默认编码。"""
    data = json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(',', ':'), allow_nan=False).encode('utf-8')
    return hashlib.sha256(data).hexdigest()


def sha256_file(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read_json(path):
    """重复键、NaN 和 Infinity 都必须报错，不能让解析器覆盖验签字段。"""
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f'JSON 重复字段：{key}')
            result[key] = value
        return result
    def invalid(value):
        raise ValueError(f'JSON 非有限常数：{value}')
    return json.loads(Path(path).read_text(encoding='utf-8'),
                      object_pairs_hook=unique, parse_constant=invalid)


def relative_path(value, *, output=False):
    """只接受项目相对路径；部署输入与产物均不得越过真实项目边界。"""
    text = str(value)
    windows = PureWindowsPath(text)
    if not text or windows.drive or windows.root or PurePosixPath(text).is_absolute():
        raise ValueError('部署路径必须为项目相对路径')
    path = ROOT / text.replace('\\', '/')
    resolved = path.resolve()
    if not resolved.is_relative_to(ROOT):
        raise ValueError('部署路径不能离开 v3 项目')
    if output and (not resolved.is_relative_to(ROOT / 'artifacts') or resolved == ROOT / 'artifacts'):
        raise ValueError('生成物必须位于 artifacts 子目录')
    # 逐段拒绝链接，防止包验证后经 junction/symlink 被换到另一棵目录树。
    current = path
    while current != ROOT:
        if current.is_symlink() or getattr(current, 'is_junction', lambda: False)():
            raise ValueError('部署路径不能经过符号链接或 junction')
        current = current.parent
    return resolved


def safe_member(directory, name, *, exists=True):
    """清单及 ONNX external data 只可引用包内规范相对文件名。"""
    if not isinstance(name, str) or not name or '\\' in name or ':' in name:
        raise ValueError('包成员必须为规范相对路径')
    path = PurePosixPath(name)
    if path.is_absolute() or any(part in ('', '.', '..') for part in name.split('/')):
        raise ValueError('拒绝包路径穿越或绝对路径')
    root = Path(directory).resolve()
    candidate = root.joinpath(*path.parts)
    current = candidate
    while current != root:
        if current.is_symlink() or getattr(current, 'is_junction', lambda: False)():
            raise ValueError('包成员不能为链接或经过链接')
        current = current.parent
    if not candidate.resolve().is_relative_to(root):
        raise ValueError('包成员越过根目录')
    if exists and not candidate.is_file():
        raise FileNotFoundError(f'包成员不存在：{name}')
    return candidate


def validate_manifest(manifest, task=None, *, exact_contract=True):
    """严格 v3 接口；独立 ORT 子进程用已验签的参考合同避免安装第二份 torch。"""
    if (not isinstance(manifest, dict) or type(manifest.get('schema_version')) is not int
            or manifest['schema_version'] != 3 or manifest.get('interface') != INTERFACE
            or manifest.get('format') != 'onnx' or manifest.get('task') not in ('variance', 'acoustic', 'vocoder')):
        raise ValueError('只接受 schema_version=3 / chaosinger.v3.onnx.v1 部署包')
    if task is not None and manifest['task'] != task:
        raise ValueError(f'需要 {task} 部署包')
    # 新词表合同要求显式元数据；旧 <PAD> 包不能靠重新写 passed 获得兼容性。
    from deployment.speakers import TABLE_NAMES, PHONEME_METADATA_NAMES, validate_deployment_tables
    names = (*TABLE_NAMES, *PHONEME_METADATA_NAMES)
    if not all(name in manifest for name in names):
        raise ValueError('部署包缺少vocab_size/global_phonemes/merged_phoneme_groups完整词表元数据')
    tables = validate_deployment_tables({name: manifest[name] for name in names})
    if (any(tables[name] != manifest[name] for name in PHONEME_METADATA_NAMES)
            or manifest.get('tables_sha256') != canonical_hash(tables)):
        raise ValueError('部署包词表元数据未规范化或tables_sha256不一致')
    contract = manifest.get('state_contract')
    if (not isinstance(contract, dict) or contract.get('schema_version') != 3
            or contract.get('revision') != 3 or contract.get('interface') != INTERFACE
            or contract.get('state_dim') != 32 or len(contract.get('fields', [])) != 32
            or canonical_hash(contract) != manifest.get('state_contract_sha256')
            or manifest.get('state_contract_sha256') != CONTRACT_SHA256_V1):
        raise ValueError('必须声明完整 v3 32 维状态和正确摘要，拒绝旧19维接口')
    if exact_contract:
        from basics.contract import require_contract
        require_contract(contract)
    if manifest.get('source_filter_revision') != 3:
        raise ValueError('只允许 source_filter_revision=3')
    for key in ('inputs', 'outputs'):
        names = manifest.get(key)
        if (not isinstance(names, list) or not names or len(set(names)) != len(names)
                or any(not isinstance(name, str) or not name for name in names)):
            raise ValueError(f'部署 {key} 必须为唯一非空名称表')
    if not isinstance(manifest.get('files'), dict) or not manifest['files']:
        raise ValueError('部署包缺少 SHA256 文件清单')
    if manifest['task'] in ('variance', 'acoustic'):
        mode = manifest.get('speaker_mode')
        if mode not in ('runtime_id', 'frozen'):
            raise ValueError('公开声库缺少有效的 speaker_mode（runtime_id/frozen）')
        if mode == 'frozen':
            if (type(manifest.get('frozen_speaker_id')) is not int
                    or manifest['frozen_speaker_id'] != 0
                    or len(manifest['speakers']) != 1
                    or 'speaker_id' in manifest['inputs']):
                raise ValueError('冻结声线模式必须固定为第 0 行并移除 speaker_id 输入')
        elif manifest.get('frozen_speaker_id') is not None or 'speaker_id' not in manifest['inputs']:
            raise ValueError('运行时声线模式必须保留 speaker_id 输入且不设置 frozen_speaker_id')
        embeddings = manifest.get('speaker_embeddings')
        if (not isinstance(embeddings, dict)
                or embeddings.get('dtype') != 'float32_little_endian'
                or type(embeddings.get('dimension')) is not int or embeddings['dimension'] < 1
                or not isinstance(embeddings.get('files'), dict)
                or set(embeddings['files']) != set(manifest['speakers'])):
            raise ValueError('speaker_embeddings 合同无效或与 speakers 表不匹配')
        if 'speaker_base' in manifest:
            from deployment.speaker_base import validate_speaker_base_contract
            validate_speaker_base_contract(manifest)
    return manifest


def verify_files(directory, manifest):
    """先验签所有外部数据，再准许 ORT/ONNX 打开图，绝不先追随图内路径。"""
    files = manifest['files']
    folded = set()
    for name, digest in files.items():
        if name.casefold() == 'manifest.json' or name.casefold() in folded:
            raise ValueError('清单存在递归自身摘要或大小写文件名冲突')
        folded.add(name.casefold())
        if not isinstance(digest, str) or not re.fullmatch('[0-9a-f]{64}', digest):
            raise ValueError('SHA256 声明无效')
        if sha256_file(safe_member(directory, name)) != digest:
            raise ValueError(f'包文件 SHA256 不匹配：{name}')
    model = manifest.get('model')
    if model not in files or not isinstance(model, str) or not model.endswith('.onnx'):
        raise ValueError('模型图必须登记在 SHA256 清单内')
    return safe_member(directory, model)


def validate_external_data(directory, model, files):
    """递归检查常量、稀疏权重与子图；load_external_data=False 防止检查前读盘。"""
    import onnx
    def tensors(message):
        # 使用protobuf消息反射覆盖function、training_info、稀疏属性和任意嵌套子图；
        # 仅扫graph.initializer会漏掉函数内Constant携带的external data路径。
        if message.DESCRIPTOR.name == 'TensorProto':
            yield message
            return
        for field, value in message.ListFields():
            if field.message_type is None:
                continue
            if field.is_repeated:
                for child in value:
                    yield from tensors(child)
            else:
                yield from tensors(value)
    locations = set()
    for tensor in tensors(model):
        if tensor.data_location != onnx.TensorProto.EXTERNAL:
            continue
        pairs = [(entry.key, entry.value) for entry in tensor.external_data]
        if len(dict(pairs)) != len(pairs):
            raise ValueError('external data 含重复字段')
        attributes = dict(pairs)
        if set(attributes) - {'location','offset','length','checksum'}:
            raise ValueError('external data含未支持字段，拒绝隐藏basepath或路径重定向')
        location = attributes.get('location')
        path = safe_member(directory, location)
        if location not in files:
            raise ValueError('external data 未被 SHA256 清单覆盖')
        offset = int(attributes.get('offset', '0'))
        length = int(attributes.get('length', str(path.stat().st_size - offset)))
        if offset < 0 or length < 0 or offset + length > path.stat().st_size:
            raise ValueError('external data 字节范围越界')
        locations.add(location)
    return locations
