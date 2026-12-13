"""扫描标准双根并批量登记来源，不猜语言或自然人的歌手身份。

默认只预览；--apply明确把登记条目原子写入所选配置。录音、CSV和数据目录
本身保持只读。一个命令可登记多来源，但必须明确提供身份规则和语言或模板。
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import json
import os
from pathlib import Path
from uuid import uuid4

import yaml

from basics.config import PROJECT_ROOT, project_path
from preprocessing.dataset_registry import (LABEL_MODES, LABEL_MODE_ALIASES, _norm_label_mode,
    _read_config, registration_defaults, resolve_prelabeled_no_label, scan_registry, validate_sample_identity)


def register_datasets(config_path='configs/dataset.yaml', *, label_mode, dataset_names=None,
                      speaker=None, speaker_template=None, language=None, metadata_template=None,
                      stages=None, quality_tier=None, apply=False):
    """对未注册目录生成显式条目；先把整个候选配置验真，再替换正式YAML。"""
    # 手册及公开 YAML 使用 no_label，登记身份和缓存仍使用原有规范名。
    label_mode = _norm_label_mode(label_mode)
    if label_mode not in LABEL_MODES or type(apply) is not bool:
        raise ValueError('必须显式选择双轨之一，apply必须为布尔值')
    # 省略阶段/质量时分别按轨道补齐；显式收窄 full_label 为 pretrain 仍然有效。
    defaults = registration_defaults(label_mode)
    resolved_stages = defaults['stages'] if stages is None else stages
    resolved_quality = defaults['quality_tier'] if quality_tier is None else quality_tier
    validate_sample_identity({'dataset_name': 'registration_request', 'label_mode': label_mode,
        'stages': resolved_stages, 'quality_tier': resolved_quality})
    if speaker is not None and speaker_template is not None:
        raise ValueError('固定speaker与speaker_template不能同时指定')
    original_path = project_path(config_path, output=True)
    original = original_path.read_bytes()
    document, config = _read_config(config_path)
    registry = scan_registry(config_path)
    if config.read_bytes() != original:
        raise RuntimeError('扫描期间配置发生变化，拒绝覆盖并发编辑')
    template = document.get('registration_templates', {}).get(metadata_template, {})
    if metadata_template is not None and not template:
        raise ValueError('不存在显式指定的metadata_template')
    if language is None:
        language = template.get('language')
    # 已标注输入由实际词典决定可用语言，不能用 ASR 的语种表限制韩语、闽南语等。
    if not isinstance(language, str) or language not in document['_phoneme_policy']['dictionaries']:
        raise ValueError('请显式指定配置中已声明词典的 language，或选择含该语言的注册模板')
    if speaker is None and speaker_template is None and 'speaker' not in template:
        raise ValueError('请明确提供speaker/speaker_template或含身份规则的模板，禁止根据目录猜个人身份')
    if speaker_template is not None:
        if not isinstance(speaker_template, str) or '{dataset_name}' not in speaker_template:
            raise ValueError('speaker_template须显式包含{dataset_name}，用于创建来源身份而非识别人名')
        # 只允许这一个命名替换；拒绝任意format属性/索引访问和未声明占位符。
        if '{' in speaker_template.replace('{dataset_name}', '') or '}' in speaker_template.replace('{dataset_name}', ''):
            raise ValueError('speaker_template只允许{dataset_name}占位符')
    if isinstance(dataset_names, str):
        raise ValueError('dataset_names必须为名称列表，不接受字符串拆字')
    names = None if dataset_names is None else list(dataset_names)
    if names is not None and (not names or len(set(names)) != len(names)):
        raise ValueError('dataset_names必须为无重复非空名称列表')
    pending = [item for item in registry['pending_registration'] if item['label_mode'] == label_mode]
    available = {item['dataset_name'] for item in pending}
    if names is not None and set(names) - available:
        raise ValueError('指定目录不存在、属于另一轨或已经登记：' + ','.join(sorted(set(names) - available)))
    selected = pending if names is None else [item for item in pending if item['dataset_name'] in names]
    # _read_config携带派生的运行时词典策略；它不是可写YAML字段。
    # 仅回写公开声明，避免下一次严格加载拒绝刚刚生成的配置。
    candidate = {key: deepcopy(value) for key, value in document.items() if not key.startswith('_')}
    added = []
    for item in selected:
        name = item['dataset_name']
        # 纯音频需要走 auto_label.model_preflight；批量登记遇到不支持的语种时
        # 拒绝整个请求，避免部分数据已落盘、剩余数据到二值化时才报错。
        if label_mode == 'auto_vocal2midi2' and language not in ('zh', 'ja', 'en', 'yue'):
            source = {**template, 'root': item['raw_data_dir']}
            if resolve_prelabeled_no_label(source) is None:
                raise ValueError(f'{name} 缺少预标注，自动标注不支持 language={language}')
        entry = {'name': name + '__' + label_mode, 'dataset_name': name, 'label_mode': label_mode,
                 'stages': list(resolved_stages), 'quality_tier': resolved_quality, 'language': language}
        if metadata_template is not None:
            entry['metadata_template'] = metadata_template
        if speaker is not None:
            entry['speaker'] = speaker
        elif speaker_template is not None:
            entry['speaker'] = speaker_template.replace('{dataset_name}', name)
        validate_sample_identity(entry)
        candidate['datasets'].append(entry)
        added.append(entry)
    result = {'schema_version': 3, 'config': config_path, 'label_mode': label_mode,
              'discovered_count': registry['discovered_count'], 'registered_count_before': registry['registered_count'],
              'added_count': len(added), 'added': added, 'applied': False, 'input_audio_changed': False}
    if not added:
        return result
    # 同目录临时配置复用完整扫描器，发现路径/模板/重复来源问题时原文件保持原样。
    temporary = config.with_name('.' + config.stem + '.' + uuid4().hex + '.yaml')
    try:
        text = yaml.safe_dump(candidate, allow_unicode=True, sort_keys=False)
        with temporary.open('x', encoding='utf-8', newline='\n') as stream:
            stream.write('# 由显式扫描注册命令更新；模型、录音及身份规则均未自动推断。\n')
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        scan_registry(temporary.relative_to(PROJECT_ROOT).as_posix())
        if apply:
            if config.read_bytes() != original:
                raise RuntimeError('注册期间配置发生变化，拒绝覆盖并发编辑')
            os.replace(temporary, config)
            result['applied'] = True
    finally:
        temporary.unlink(missing_ok=True)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/dataset.yaml')
    parser.add_argument('--label-mode', required=True, choices=(*LABEL_MODES, *LABEL_MODE_ALIASES))
    parser.add_argument('--dataset-name', action='append', dest='dataset_names', help='省略时批量登记该轨全部未注册目录')
    identity = parser.add_mutually_exclusive_group()
    identity.add_argument('--speaker', help='明确的训练身份名称，不识别真实人名')
    identity.add_argument('--speaker-template', help='显式命名规则，例如source:{dataset_name}')
    parser.add_argument('--language', help='须在所选配置的 dictionaries 中声明')
    parser.add_argument('--metadata-template', help='复用dataset.yaml中显式声明的身份/语言/歌曲分组规则')
    parser.add_argument('--stage', action='append', dest='stages', choices=('pretrain', 'finetune'))
    parser.add_argument('--quality-tier', choices=('standard', 'high'),
                        help='省略时两轨均默认使用 standard')
    parser.add_argument('--apply', action='store_true')
    args = parser.parse_args(argv)
    if Path.cwd().resolve() != PROJECT_ROOT:
        raise ValueError('请从v3项目根执行扫描注册')
    result = register_datasets(args.config, label_mode=args.label_mode, dataset_names=args.dataset_names,
        speaker=args.speaker, speaker_template=args.speaker_template, language=args.language,
        metadata_template=args.metadata_template, stages=args.stages,
        quality_tier=args.quality_tier, apply=args.apply)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result


if __name__ == '__main__':
    main()
