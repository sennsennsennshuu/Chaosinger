"""只按显式声线映射重包现有 VAR；不导出、不推理、不改任何模型字节。"""
from __future__ import annotations

import argparse
from copy import deepcopy
import json
import math
import os
from pathlib import Path
import re
import shutil
import struct
import sys
import tempfile

# 两种调用方式均从真实项目根解析输入，绝不依赖临时工作目录。
if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from basics.config import PROJECT_ROOT, project_path
from basics.controls import registry_hash, require_registration_compatible
from basics.vocal_outputs import VARIANCE_INTERFACE, VARIANCE_OUTPUT_NAMES, vocal_output_contract
from deployment.native import sha256_file
from deployment.voicebank_config import (
    PUBLIC_CONFIG_FILES, verify_voicebank_config, write_voicebank_config,
)
from utils.audio import AudioSpec

_ALIAS = re.compile(r'[A-Za-z0-9_-]+', re.ASCII)
_DIGEST = re.compile(r'[0-9a-fA-F]{64}', re.ASCII)
_NOTICES = {'LICENSE', 'LICENSE.txt', 'COPYING', 'NOTICE', 'NOTICE.txt',
            'NOTICE.zh-CN.txt', 'STATEMENTS.txt'}
_RESERVED = {'CON', 'PRN', 'AUX', 'NUL',
             *(f'COM{i}' for i in range(1, 10)), *(f'LPT{i}' for i in range(1, 10))}
# 只接受现有公开 schema，不能借重包把训练配置或样本清单带入公开目录。
_FIELDS = {
    'schema_version', 'format', 'model_version', 'interface', 'model', 'graphs',
    'audio', 'opset', 'vocabulary', 'languages', 'speakers', 'speaker_mode',
    'speaker_embeddings', 'frozen_speaker_id', 'includes_vocoder', 'flow_steps',
    'noise', 'inputs', 'outputs', 'controls', 'input_contract', 'validation',
    'files', 'task', 'vocal_outputs', 'voicing_threshold', 'config',
}


def _json_pairs(pairs):
    """JSON 键保留大小写，但拒绝重复同名键，防止摘要/资产声明被覆盖。"""
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f'JSON 重复键：{key}')
        result[key] = value
    return result


def _read_manifest(directory):
    path = directory / 'manifest.json'
    if not path.is_file() or path.is_symlink() or path.is_junction() or path.resolve().parent != directory:
        raise ValueError('manifest 必须为包内真实文件，不能路径越界')
    before = sha256_file(path)
    text = path.read_text(encoding='utf-8')
    if sha256_file(path) != before:
        raise ValueError('读取期间原 manifest 改变，拒绝发布')
    manifest = json.loads(text, object_pairs_hook=_json_pairs,
                          parse_constant=lambda value: _invalid_number(value))
    return manifest, before


def _invalid_number(value):
    raise ValueError(f'JSON 不允许非有限常量：{value}')


def _basename(name):
    """同时按 Windows 和 POSIX 规则拒绝路径、设备名及隐式尾点/尾空格。"""
    if (not isinstance(name, str) or not name or name in ('.', '..')
            or any(char in name for char in '/\\:\x00<>|?*"')
            or any(ord(char) < 32 for char in name)
            or name != name.rstrip(' .') or name.split('.')[0].upper() in _RESERVED):
        raise ValueError(f'非法资产文件名或路径越界：{name!r}')
    return name


def _real_directory(value):
    """重包的输入、输出都必须为项目内相对路径，且不能经过目录链接。"""
    raw = Path(value)
    if raw.is_absolute() or raw.drive or raw.root or '..' in raw.parts:
        raise ValueError('输入和输出必须使用项目内相对路径，不能包含 ..')
    cursor = PROJECT_ROOT
    for part in raw.parts:
        cursor /= part
        if cursor.is_symlink() or cursor.is_junction():
            raise ValueError('包路径不能经过符号链接或目录联接')
    return project_path(value, output=True)


def _table(table, *, padding=False):
    if (not isinstance(table, dict) or not table
            or any(not isinstance(key, str) or not key for key in table)
            or any(type(row) is not int for row in table.values())
            or sorted(table.values()) != list(range(len(table)))
            or (padding and table.get('<pad>') != 0)):
        raise ValueError('符号表必须有唯一连续整数编号，音素表必须含 <pad>:0')


def _verify_files(directory, manifest):
    """完整覆盖实际目录；既拒绝清单外文件，也逐项验证全部原始 SHA256。"""
    if not isinstance(manifest, dict):
        raise ValueError('manifest 根节点必须为对象')
    files = manifest.get('files')
    if not isinstance(files, dict) or 'manifest.json' in files:
        raise ValueError('manifest.files 无效，不能递归登记 manifest 自身')
    names = [_basename(name) for name in files]
    if len({name.casefold() for name in names + ['manifest.json']}) != len(names) + 1:
        raise ValueError('资产文件名碰撞（大小写不敏感）')
    if {item.name for item in directory.iterdir()} != set(names) | {'manifest.json'}:
        raise ValueError('包内有未知额外文件、子目录或缺失资产')
    for name in names + ['manifest.json']:
        item = directory / name
        if (not item.is_file() or item.is_symlink() or item.is_junction()
                or item.resolve().parent != directory):
            raise ValueError(f'资产必须是包内真实文件：{name}')
        if name in files:
            digest = files[name]
            if not isinstance(digest, str) or not _DIGEST.fullmatch(digest):
                raise ValueError(f'资产摘要格式错误：{name}')
            if sha256_file(item).casefold() != digest.casefold():
                raise ValueError(f'原包资产 SHA256 摘要错误：{name}')


def _verify_spec(directory, manifest):
    """沿用既有 VAR v4 与公开 config，不接受训练配置或不同任务的伪装包。"""
    if not isinstance(manifest, dict) or set(manifest) != _FIELDS:
        raise ValueError('只接受完整既有 VAR v4 公开 manifest 字段，不允许额外训练字段')
    expected = {'schema_version': 2, 'format': 'onnx', 'model_version': '2',
                'task': 'variance', 'interface': VARIANCE_INTERFACE,
                'model': 'model.onnx', 'graphs': {'variance': 'model.onnx'},
                'config': 'config.yaml', 'includes_vocoder': False,
                'flow_steps': 0, 'noise': None}
    for key, value in expected.items():
        # 使用 JSON 类型比较，避免把 bool 当作整数规格。
        if json.dumps(manifest[key], sort_keys=True) != json.dumps(value, sort_keys=True):
            raise ValueError(f'VAR 公开规格错误：{key}')
    if type(manifest['opset']) is not int or manifest['opset'] < 1:
        raise ValueError('ONNX opset 必须为正整数')
    if not isinstance(manifest['audio'], dict) or set(manifest['audio']) != set(AudioSpec.__dataclass_fields__):
        raise ValueError('audio 必须包含完整公开规格，不能依赖默认值补齐')
    AudioSpec(**manifest['audio'])
    for key in ('vocabulary', 'languages', 'speakers'):
        _table(manifest[key], padding=key == 'vocabulary')
    for language in manifest['languages']:
        if not re.fullmatch(r'[a-z]{2,3}(?:-[A-Za-z0-9]{2,8})*', language):
            raise ValueError('语言表含非公开语言键')
    for phone in manifest['vocabulary']:
        if phone == '<pad>':
            continue
        language, separator, value = phone.partition(':')
        if (not separator or language not in manifest['languages'] or not value
                or any(char in value for char in '/\\:\x00\n\r')):
            raise ValueError('音素表不满足 language:phoneme 公开规范')
    speakers = manifest['speakers']
    mode = manifest['speaker_mode']
    if mode == 'frozen':
        if len(speakers) != 1 or type(manifest['frozen_speaker_id']) is not int or manifest['frozen_speaker_id'] != 0 or 'speaker_id' in manifest['inputs']:
            raise ValueError('冻结声线规格错误')
    elif mode != 'runtime_id' or manifest['frozen_speaker_id'] is not None or 'speaker_id' not in manifest['inputs']:
        raise ValueError('运行时声线规格错误')
    embedding = manifest['speaker_embeddings']
    if (set(embedding) != {'files', 'dtype', 'dimension'}
            or embedding['dtype'] != 'float32_little_endian'
            or type(embedding['dimension']) is not int or embedding['dimension'] < 1
            or not isinstance(embedding['files'], dict)
            or set(embedding['files']) != set(speakers)
            or any(not isinstance(name, str) for name in embedding['files'].values())):
        raise ValueError('embedding 规格或声线引用错误')
    embedding_files = list(embedding['files'].values())
    if len(set(name.casefold() for name in embedding_files)) != len(embedding_files):
        raise ValueError('embedding 文件名碰撞')
    for name in embedding_files:
        _basename(name)
        if not name.endswith('.emb'):
            raise ValueError('embedding 必须使用 .emb 文件')
        data = (directory / name).read_bytes()
        if len(data) != 4 * embedding['dimension'] or not all(math.isfinite(item[0]) for item in struct.iter_unpack('<f', data)):
            raise ValueError('embedding 字节长度或有限值错误')
    allowed = {'model.onnx', *PUBLIC_CONFIG_FILES, *embedding_files} | _NOTICES
    if 'LICENSE' not in manifest['files'] or not {'model.onnx', *PUBLIC_CONFIG_FILES, *embedding_files} <= set(manifest['files']):
        raise ValueError('包缺少模型、embedding、公开配置或 LICENSE')
    if set(manifest['files']) - allowed:
        raise ValueError('manifest 登记了未知额外文件')
    require_registration_compatible(manifest['controls'].get('registration_control'))
    if (manifest['controls'].get('registry_hash') != registry_hash()
            or tuple(manifest['outputs']) != VARIANCE_OUTPUT_NAMES
            or manifest['vocal_outputs'] != vocal_output_contract()):
        raise ValueError('VAR v4 控制及输出契约错误')
    if not verify_voicebank_config(directory, manifest):
        raise ValueError('现有 VAR 包必须包含已绑定的公开 config')


def _text_check(text, forbidden, label):
    for name in forbidden:
        if name.casefold() in text.casefold():
            raise ValueError(f'{label} 仍含显式映射来源文本 {name!r}；保持原字节并停止，不能自动删除署名或改写模型')


def _verify_graph(directory, manifest, forbidden):
    """只解析现有 ONNX 的公开规格/文本，不构造模型、不导出、不运行 ORT。"""
    import onnx

    graph = onnx.load_model(str(directory / 'model.onnx'), load_external_data=False)
    if {item.key: item.value for item in graph.metadata_props}.get('chaosinger.registration_control_revision') != '2':
        raise ValueError('实际图缺少独立声区revision2标记，不能只改manifest重包旧图')
    if ([item.name for item in graph.graph.input] != manifest['inputs']
            or [item.name for item in graph.graph.output] != manifest['outputs']):
        raise ValueError('ONNX 实际输入输出与公开 manifest 不一致')
    if not any(item.domain in ('', 'ai.onnx') and item.version == manifest['opset'] for item in graph.opset_import):
        raise ValueError('ONNX 实际 opset 与 manifest 不一致')

    def visit(message):
        # 数值 raw_data 不按文本搜索，避免误判浮点位型；真正文本字段逐层检查。
        if message.DESCRIPTOR.name == 'TensorProto' and (message.external_data or message.data_location == onnx.TensorProto.EXTERNAL):
            raise ValueError('本小入口仅支持现有内嵌权重 VAR，拒绝遗漏 externaldata')
        for field, value in message.ListFields():
            values = value if field.is_repeated else (value,)
            for item in values:
                if field.type == field.TYPE_MESSAGE:
                    visit(item)
                elif field.type == field.TYPE_STRING:
                    _text_check(item, forbidden, 'ONNX 本体')
                elif field.type == field.TYPE_BYTES and field.name != 'raw_data':
                    _text_check(item.decode('utf-8', errors='replace'), forbidden, 'ONNX 文本属性')
    visit(graph)


def repackage_variance(source_dir: str, output_dir: str, speaker_map: dict[str, str]) -> dict:
    """显式改名并返回新 manifest；所有其它公开字段及模型/embedding 字节保持。"""
    if Path.cwd().resolve() != PROJECT_ROOT:
        raise ValueError('请在 v2 项目根目录执行重包')
    source, output = _real_directory(source_dir), _real_directory(output_dir)
    if not source.is_dir():
        raise FileNotFoundError('找不到输入 VAR 包')
    if output.exists() or output.is_symlink() or output.is_junction():
        raise FileExistsError('输出目录已存在，拒绝覆盖')
    if output.is_relative_to(source) or not output.parent.is_dir():
        raise ValueError('输出不能位于原包内，且父目录必须已存在')
    original, original_manifest_sha = _read_manifest(source)
    _verify_files(source, original)
    _verify_spec(source, original)
    if not isinstance(speaker_map, dict) or not speaker_map or set(speaker_map) - set(original['speakers']):
        raise ValueError('声线映射为空或含未知原声线；不自动猜测来源语义')
    aliases = {name: speaker_map.get(name, name) for name in original['speakers']}
    for name in aliases.values():
        if not isinstance(name, str) or not _ALIAS.fullmatch(name) or name.upper() in _RESERVED:
            raise ValueError('中性声线名必须为安全 ASCII 名称')
    if len({name.casefold() for name in aliases.values()}) != len(aliases):
        raise ValueError('中性声线名称碰撞')
    forbidden = [name for name, renamed in speaker_map.items() if name.casefold() != renamed.casefold()]
    manifest = deepcopy(original)
    manifest['speakers'] = {aliases[name]: row for name, row in original['speakers'].items()}
    old_embeddings = original['speaker_embeddings']['files']
    renames = {old_embeddings[name]: aliases[name] + '.emb' for name in speaker_map}
    destination_names = [renames.get(name, name) for name in original['files']]
    if len({name.casefold() for name in destination_names}) != len(destination_names):
        raise ValueError('目标资产文件名碰撞')
    manifest['speaker_embeddings']['files'] = {aliases[name]: renames.get(file, file) for name, file in old_embeddings.items()}
    manifest['files'] = {renames.get(name, name): digest for name, digest in original['files'].items()}
    _text_check(json.dumps(manifest, ensure_ascii=False), forbidden, '公开 manifest')
    for name in set(original['files']) & _NOTICES:
        _text_check((source / name).read_text(encoding='utf-8'), forbidden, f'许可证/NOTICE {name}')
    _verify_graph(source, original, forbidden)

    # 仅 staging 属于本次调用；正式源目录与突然出现的并发目标都不能清理。
    stage = Path(tempfile.mkdtemp(prefix=f'.{output.name}.', suffix='.staging', dir=output.parent))
    try:
        for name, digest in original['files'].items():
            if name not in PUBLIC_CONFIG_FILES:
                target = stage / renames.get(name, name)
                shutil.copyfile(source / name, target)
                if sha256_file(target).casefold() != digest.casefold():
                    raise ValueError('复制期间来源资产改变，拒绝发布')
        manifest['files'] = {item.name: sha256_file(item) for item in stage.iterdir()}
        write_voicebank_config(stage, manifest)
        (stage / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2,
            allow_nan=False) + '\n', encoding='utf-8')
        # 回读实际落盘的 manifest，再校验全部资产与公开配置，避免只验证内存对象。
        reread, _ = _read_manifest(stage)
        if reread != manifest:
            raise ValueError('新 manifest 回读内容与计划不一致')
        _verify_files(stage, reread)
        _verify_spec(stage, reread)
        for name in PUBLIC_CONFIG_FILES:
            _text_check((stage / name).read_text(encoding='utf-8'), forbidden, f'公开配置 {name}')
        # 发布前再次检查原包，防止并发修改被当成同一输入。
        if sha256_file(source / 'manifest.json') != original_manifest_sha:
            raise ValueError('原 manifest 在复制期间改变，拒绝发布')
        _verify_files(source, original)
        if output.exists() or output.is_symlink() or output.is_junction():
            raise FileExistsError('输出目录被并发创建，拒绝覆盖')
        # Windows rename 原生拒绝已存在的目标；不使用 replace。
        stage.rename(output)
        return manifest
    finally:
        if stage.exists():
            if stage.parent != output.parent or not stage.resolve().is_relative_to(PROJECT_ROOT):
                raise RuntimeError('临时目录安全检查失败，拒绝清理')
            shutil.rmtree(stage)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description='现有 VAR v4 中性重包；不改变 ONNX 或 embedding 数值')
    parser.add_argument('--source', required=True, help='项目内现有 VAR 包目录')
    parser.add_argument('--out', '--output', dest='out', required=True, help='父目录已存在、目标尚不存在的项目相对目录')
    parser.add_argument('--speaker', action='append', required=True, metavar='OLD=NEUTRAL',
                        help='显式改名，可重复；未列出的声线保持原名，不猜数据集语义')
    args = parser.parse_args(argv)
    mapping = {}
    for selection in args.speaker:
        old, separator, new = selection.partition('=')
        if not separator or not old or not new or old in mapping:
            raise ValueError('每个 --speaker 必须为唯一的 OLD=NEUTRAL')
        mapping[old] = new
    manifest = repackage_variance(args.source, args.out, mapping)
    print(json.dumps({'output': args.out, 'speakers': manifest['speakers'],
        'model_sha256_unchanged': manifest['files']['model.onnx'],
        'files_verified': len(manifest['files']), 'inference_executed': False},
        ensure_ascii=False, allow_nan=False))
    return 0


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except (ValueError, TypeError, KeyError, OSError) as error:
        print(f'VAR 重包失败：{error}', file=sys.stderr)
        raise SystemExit(1)
