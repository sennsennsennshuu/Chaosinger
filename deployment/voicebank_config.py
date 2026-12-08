"""v3 公开推理配置（对齐 v2 的 config.yaml 声库格式）与真实词表元数据校验。

所有资产路径均相对于组件目录；var/ 与 aco/ 输出 config.yaml、phonemes.json、
languages.json、phonemes.meta.json、tables.json 以及 .emb / base.emb；
vocoder/ 输出 config.yaml、manifest.json、model.onnx 与 LICENSE。
"""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import yaml

from basics.oral_alias import MOUTH_OPENING_ALIAS_CONTRACT
from deployment.contracts import read_json, sha256_file
from deployment.speakers import TABLE_NAMES, PHONEME_METADATA_NAMES, validate_deployment_tables

CONFIG_NAME = 'config.yaml'
PHONEME_METADATA_NAME = 'phonemes.meta.json'
PUBLIC_CONFIG_FILES = (CONFIG_NAME, 'phonemes.json', 'languages.json', 'tables.json', PHONEME_METADATA_NAME)


def _canonical(value) -> str:
    """按统一 JSON 序列化比较配置语义，避免 True/1 或字段顺序差异。"""
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False,
                      separators=(',', ':'))


def build_voicebank_config(manifest):
    """生成对齐 v2 字段布局并保留 v3 物理状态与跨语种词表契约的公开 YAML 配置。"""
    task = manifest.get('task')
    audio = manifest['audio']
    if task == 'vocoder':
        result = {
            'schema_version': manifest['schema_version'],
            'engine': 'chaosinger',
            'task': task,
            'interface': manifest['interface'],
            'vocoder': manifest['model'],
            'manifest': 'manifest.json',
            'sample_rate': audio['sample_rate'],
            'hop_size': audio['hop_size'],
            'num_mel_bins': audio['num_mels'],
            'inputs': list(manifest['inputs']),
            'outputs': list(manifest['outputs']),
            'source_filter_revision': manifest['source_filter_revision'],
            'state_contract_sha256': manifest['state_contract_sha256'],
        }
        if 'source_upp' in manifest:
            result['source_upp'] = manifest['source_upp']
        if 'source_sample_rate' in manifest:
            result['source_sample_rate'] = manifest['source_sample_rate']
        return result
    if task not in ('variance', 'acoustic'):
        raise ValueError('公开 YAML 配置仅用于 v3 Variance、Acoustic 或 Vocoder')
    speakers = manifest['speakers']
    names = sorted(speakers, key=speakers.__getitem__)
    if list(range(len(names))) != [speakers[name] for name in names]:
        raise ValueError('公开说话人编号必须连续且唯一')
    result = {
        'schema_version': manifest['schema_version'],
        'engine': 'chaosinger',
        'interface': manifest['interface'],
        'task': task,
        task: manifest['model'],
        'manifest': 'manifest.json',
        'phonemes': 'phonemes.json',
        'phonemes_metadata': manifest.get('phonemes_metadata', PHONEME_METADATA_NAME),
        'languages': 'languages.json',
        'phoneme_encoding': 'language:phoneme',
        'sample_rate': audio['sample_rate'],
        'hop_size': audio['hop_size'],
        'fft_size': audio['n_fft'],
        'win_size': audio['win_size'],
        'num_mel_bins': audio['num_mels'],
        'mel_fmin': audio['fmin'],
        'mel_fmax': audio['fmax'],
        'mel_scale': 'slaney',
        'mel_base': 'e',
        'speakers': names,
        'speaker_mode': manifest['speaker_mode'],
        'frozen_speaker_id': manifest['frozen_speaker_id'],
        'speaker_embeddings': deepcopy(manifest['speaker_embeddings']),
        'inputs': list(manifest['inputs']),
        'outputs': list(manifest['outputs']),
        'state_contract_sha256': manifest['state_contract_sha256'],
        'source_filter_revision': manifest['source_filter_revision'],
        'vocab_size': manifest['vocab_size'],
        'global_phonemes': list(manifest['global_phonemes']),
        'merged_phoneme_groups': deepcopy(manifest['merged_phoneme_groups']),
        'dictionary_sha256': deepcopy(manifest['dictionary_sha256']),
        'tables_sha256': manifest['tables_sha256'],
        'state_aliases': {'mouth_opening': deepcopy(MOUTH_OPENING_ALIAS_CONTRACT)},
    }
    if 'speaker_base' in manifest:
        from deployment.speaker_base import validate_speaker_base_contract
        result['speaker_base'] = validate_speaker_base_contract(manifest)
    if task == 'variance':
        result.update(
            predict_dur='durations' in manifest['outputs'],
            predict_pitch='f0' in manifest['outputs'],
            predict_vocal_state='condition_state' in manifest['outputs'],
        )
    else:
        result.update(
            includes_vocoder=False,
            flow_steps=manifest.get('flow_steps', 8),
        )
        if 'vocoder' in manifest:
            result['vocoder'] = deepcopy(manifest['vocoder'])
    return result


def _table_documents(manifest):
    """先校验完整表，再生成三表总文档及 phonemes.json 的独立配套元数据。"""
    tables = validate_deployment_tables({name: manifest[name] for name in (*TABLE_NAMES, *PHONEME_METADATA_NAMES)})
    metadata = {'schema_version': 3, **{name: tables[name] for name in PHONEME_METADATA_NAMES},
                'tables_sha256': manifest['tables_sha256']}
    return {'schema_version': 3, **tables}, metadata


def write_voicebank_config(directory, manifest):
    """写入与 v2 一致的 config.yaml 及配套词表资产，并将摘要登记进 manifest。"""
    directory = Path(directory)
    manifest['config'] = CONFIG_NAME
    if manifest.get('task') != 'vocoder':
        manifest['phonemes_metadata'] = PHONEME_METADATA_NAME
        tables, metadata = _table_documents(manifest)
        json_documents = (
            ('phonemes.json', manifest['vocabulary']),
            ('languages.json', manifest['languages']),
            ('tables.json', tables),
            (PHONEME_METADATA_NAME, metadata),
        )
        for name, value in json_documents:
            (directory / name).write_text(
                json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n',
                encoding='utf-8',
            )
    content = (
        '# Chaosinger v3 公开推理配置；所有资产路径均相对于本目录。\n'
        '# 真实图接口由 engine/interface 标识，完整性由 manifest.json 校验。\n'
    )
    content += yaml.safe_dump(
        build_voicebank_config(manifest),
        allow_unicode=True,
        sort_keys=False,
        default_flow_style=False,
    )
    (directory / CONFIG_NAME).write_text(content, encoding='utf-8')
    if isinstance(manifest.get('files'), dict):
        names = (CONFIG_NAME,) if manifest.get('task') == 'vocoder' else PUBLIC_CONFIG_FILES
        manifest['files'].update({name: sha256_file(directory / name) for name in names})


def _verify_speaker_embeddings(directory: Path, manifest: dict) -> None:
    """校验 var/ 与 aco/ 下的 .emb 与 base.emb 文件字节长度、有限性与 SHA256。"""
    embeddings = manifest.get('speaker_embeddings')
    if not isinstance(embeddings, dict):
        raise ValueError('公开声库缺少 speaker_embeddings 声明')
    dimension = embeddings.get('dimension')
    files_map = embeddings.get('files')
    if (type(dimension) is not int or dimension < 1
            or embeddings.get('dtype') != 'float32_little_endian'
            or not isinstance(files_map, dict)
            or set(files_map) != set(manifest['speakers'])):
        raise ValueError('speaker_embeddings 声明与公开声线表或精度不匹配')
    manifest_files = manifest.get('files')
    if not isinstance(manifest_files, dict):
        return
    root = directory.resolve()
    for filename in files_map.values():
        path = root / filename
        if (filename not in manifest_files or not path.is_file() or path.is_symlink()
                or getattr(path, 'is_junction', lambda: False)()
                or path.resolve().parent != root
                or sha256_file(path) != manifest_files[filename]
                or path.stat().st_size != 4 * dimension):
            raise ValueError('声线 embedding 文件缺失、越界、长度错误或 SHA 不符：' + str(filename))
        vector = np.fromfile(path, dtype='<f4')
        if not np.isfinite(vector).all():
            raise ValueError('声线 embedding 包含非有限数值：' + str(filename))
    if 'speaker_base' in manifest:
        from deployment.speaker_base import read_speaker_base
        read_speaker_base(directory, manifest)


def verify_voicebank_config(directory, manifest):
    """加载真实包时逐文件核验 YAML、词表与 .emb 资产语义。"""
    directory = Path(directory)
    if manifest.get('config') != CONFIG_NAME:
        raise ValueError('v3 声库必须明确登记 config.yaml')
    task = manifest.get('task')
    if task != 'vocoder' and manifest.get('phonemes_metadata') != PHONEME_METADATA_NAME:
        raise ValueError('v3 声库需要明确登记 phonemes.meta.json')
    manifest_files = manifest.get('files')
    if isinstance(manifest_files, dict):
        names = (CONFIG_NAME,) if task == 'vocoder' else PUBLIC_CONFIG_FILES
        for name in names:
            file = directory / name
            if (name not in manifest_files or not file.is_file() or file.is_symlink()
                    or getattr(file, 'is_junction', lambda: False)()
                    or file.resolve().parent != directory.resolve()
                    or sha256_file(file) != manifest_files[name]):
                raise ValueError('公开配置资产缺失或摘要不符：' + name)
    try:
        actual = yaml.safe_load((directory / CONFIG_NAME).read_text(encoding='utf-8'))
        if _canonical(actual) != _canonical(build_voicebank_config(manifest)):
            raise ValueError('公开配置与真实图接口/词表元数据不相符')
    except (yaml.YAMLError, TypeError) as error:
        raise ValueError('公开 YAML 配置格式无效') from error
    if task != 'vocoder':
        for name, key in (('phonemes.json', 'vocabulary'), ('languages.json', 'languages')):
            if read_json(directory / name) != manifest[key]:
                raise ValueError(f'{name}与已训练映射不相符')
        tables, metadata = _table_documents(manifest)
        if read_json(directory / 'tables.json') != tables or read_json(directory / PHONEME_METADATA_NAME) != metadata:
            raise ValueError('tables.json或phonemes.meta.json与已验签词表语义不符')
        _verify_speaker_embeddings(directory, manifest)
    return True
