"""ACO／VAR 的公开推理配置及词表；由发布清单生成，不复制训练配置。

模型路径、音素／语言表、声线和音频规格都在包内以相对路径声明。
engine/interface 与模型的真实张量接口一致，不使用其它契约冒充兼容。
"""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path

import yaml

from deployment.native import sha256_file


CONFIG_NAME = 'config.yaml'
PUBLIC_CONFIG_FILES = (CONFIG_NAME, 'phonemes.json', 'languages.json')


def build_voicebank_config(manifest: dict) -> dict:
    """只从明确的发布字段白名单构造配置，杜绝带入训练目录／来源表。"""
    task = manifest.get('task')
    if task == 'vocoder':
        audio = manifest['audio']
        return {'schema_version': 1, 'engine': 'chaosinger', 'task': task,
                'interface': manifest['interface'], 'vocoder': manifest['model'],
                'manifest': 'manifest.json', 'sample_rate': audio['sample_rate'],
                'hop_size': audio['hop_size'], 'num_mel_bins': audio['num_mels'],
                'inputs': list(manifest['inputs']), 'outputs': list(manifest['outputs']),
                'source_filter_revision': manifest['source_filter_revision'],
                'source_phase_clock': manifest['source_phase_clock']}
    if task not in ('variance', 'acoustic'):
        raise ValueError('公开 YAML 配置仅用于拆分的 Variance／Acoustic 声库')
    audio = manifest['audio']
    speakers = manifest['speakers']
    # 编号对应部署副本的实际 embedding 行；绝不能按名称排序后重排身份。
    names = sorted(speakers, key=speakers.__getitem__)
    if list(range(len(names))) != [speakers[name] for name in names]:
        raise ValueError('公开声线编号必须连续且唯一')
    result = {
        'schema_version': 1,
        'engine': 'chaosinger',
        'interface': manifest['interface'],
        'task': task,
        task: manifest['model'],
        'manifest': 'manifest.json',
        'phonemes': 'phonemes.json',
        'languages': 'languages.json',
        'phoneme_encoding': 'language:phoneme',
        'sample_rate': audio['sample_rate'],
        'hop_size': audio['hop_size'],
        'fft_size': audio['n_fft'],
        'win_size': audio['win_size'],
        'num_mel_bins': audio['num_mels'],
        'mel_fmin': audio['fmin'],
        'mel_fmax': audio['fmax'],
        # 对应 utils.audio 的 Slaney 幅度 Mel／自然对数实现，不沿用别库数值。
        'mel_scale': 'slaney',
        'mel_base': 'e',
        'speakers': names,
        'speaker_mode': manifest['speaker_mode'],
        'frozen_speaker_id': manifest['frozen_speaker_id'],
        'speaker_embeddings': deepcopy(manifest['speaker_embeddings']),
        'inputs': list(manifest['inputs']),
        'outputs': list(manifest['outputs']),
        'controls': deepcopy(manifest['controls']),
    }
    if 'vocal_outputs' in manifest:
        result['vocal_outputs'] = deepcopy(manifest['vocal_outputs'])
    if 'speaker_base' in manifest:
        from deployment.speaker_base import validate_speaker_base_contract
        result['speaker_base'] = validate_speaker_base_contract(manifest)
    if 'acoustic_conditioning' in manifest:
        from deployment.variance_carrier import validate_carrier_contract
        if manifest['acoustic_conditioning'] is None:
            raise ValueError('显式载波条件桥不能为null；旧包应不声明此字段')
        result['acoustic_conditioning'] = validate_carrier_contract(
            manifest['acoustic_conditioning'], source_manifest=manifest)
    if task == 'variance':
        # 一个 VAR 图同时提供这三组能力，不声明不存在的 dur/pitch 子图。
        result.update(predict_dur='durations' in manifest['outputs'],
                      predict_pitch='f0' in manifest['outputs'],
                      predict_vocal_state='condition_state' in manifest['outputs'],
                      voicing_threshold=manifest['voicing_threshold'])
    else:
        from deployment.speakers import validate_acoustic_identity_manifest
        validate_acoustic_identity_manifest(manifest)
        if 'acoustic_identity_revision' in manifest:
            result['acoustic_identity_revision'] = manifest['acoustic_identity_revision']
        if 'identity_normalization' in manifest:
            result['identity_normalization'] = deepcopy(manifest['identity_normalization'])
        result.update(includes_vocoder=manifest['includes_vocoder'],
                      flow_steps=manifest['flow_steps'],
                      reflow_t0=manifest.get('reflow_t0'))
        for key in ('source_filter_revision', 'source_filter_role', 'source_phase_clock'):
            if key in manifest:
                result[key] = manifest[key]
        if 'vocoder' in manifest:
            result['vocoder'] = deepcopy(manifest['vocoder'])
    return result


def _canonical(value) -> str:
    """比较 JSON 类型而不把 Python 的 True 与整数 1 当成相同映射。"""
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False,
                      separators=(',', ':'))


def write_voicebank_config(directory: Path, manifest: dict) -> None:
    """在尚未发布的目录写入公开配置，并把三个资产摘要绑定到 manifest。

    词表沿用原数值 ID，不能拿其它声库的 phonemes.json 替代；语言命名空间
    也是训练所得输入契约的一部分。manifest 自身不参与递归哈希。
    """
    directory = Path(directory)
    manifest['config'] = CONFIG_NAME
    tables = (() if manifest['task'] == 'vocoder' else
              (('phonemes.json', manifest['vocabulary']), ('languages.json', manifest['languages'])))
    for name, table in tables:
        (directory / name).write_text(json.dumps(table, ensure_ascii=False, indent=2,
            allow_nan=False) + '\n', encoding='utf-8')
    content = ('# Chaosinger 公开推理配置；所有资产路径均相对于本目录。\n'
               '# 真实图接口由 engine/interface 标识，完整性由 manifest.json 校验。\n')
    content += yaml.safe_dump(build_voicebank_config(manifest), allow_unicode=True,
                              sort_keys=False, default_flow_style=False)
    (directory / CONFIG_NAME).write_text(content, encoding='utf-8')
    names = (CONFIG_NAME,) if manifest['task'] == 'vocoder' else PUBLIC_CONFIG_FILES
    manifest['files'].update({name: sha256_file(directory / name) for name in names})


def verify_voicebank_config(directory: Path, manifest: dict) -> bool:
    """加载时验证 YAML、词表与真实公开契约一致；旧版纯 manifest 包可继续用。

    新包的 config.yaml 不是未被读取的说明文件：模型入口、规格、声线及
    控制声明不匹配时，在创建 ORT 会话前拒绝加载。
    """
    directory = Path(directory)
    declaration = manifest.get('config')
    if declaration is None and not (directory / CONFIG_NAME).exists():
        return False
    if declaration != CONFIG_NAME:
        raise ValueError('声库 config.yaml 未正确登记在发布清单中')
    names = (CONFIG_NAME,) if manifest.get('task') == 'vocoder' else PUBLIC_CONFIG_FILES
    for name in names:
        file = directory / name
        if (name not in manifest['files'] or not file.is_file() or file.is_symlink()
                or file.is_junction() or file.resolve().parent != directory.resolve()
                or sha256_file(file) != manifest['files'][name]):
            raise ValueError('声库配置资产缺失或摘要不符：' + name)
    try:
        actual = yaml.safe_load((directory / CONFIG_NAME).read_text(encoding='utf-8'))
        if _canonical(actual) != _canonical(build_voicebank_config(manifest)):
            raise ValueError('config.yaml 与模型入口、规格、声线或控制契约不一致')
        tables = (() if manifest['task'] == 'vocoder' else
                  (('phonemes.json', manifest['vocabulary']), ('languages.json', manifest['languages'])))
        for name, expected in tables:
            actual_table = json.loads((directory / name).read_text(encoding='utf-8'))
            if _canonical(actual_table) != _canonical(expected):
                raise ValueError(name + ' 与已训练的词表／语言编号不一致')
    except (yaml.YAMLError, json.JSONDecodeError, TypeError) as error:
        raise ValueError('声库 YAML／JSON 配置格式无效') from error
    return True
