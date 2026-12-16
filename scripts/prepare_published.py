"""按已完成的原录音标注报告准备缓存，不重复运行识别与对齐。

从项目根执行。仅允许当前注册、默认词典、完整录音和全部模型仍与请求一致的报告。
标准入口再次逐片验证输出、事件、原音来源和许可。缺失或过期直接报错，不猜测替代品。
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

from preprocessing import pipeline
from preprocessing.auto_label_contract import digest, exclusive_run, relative_path


def validate_request(dataset, options, target, request):
    """逐字节验证当前的录音集合、配置、词典、模型、推理环境与已发布请求。"""
    from preprocessing.auto_label import _sources, normalize_options, model_preflight
    from basics.phonemes import build_vocabulary
    from preprocessing.dataset_registry import scan_registry
    # 仅追加的准备路径会在建表后显式传入完整词表。核对它就是本次词典的默认
    # 全量词表时，按原无词表覆盖请求验签；自定义词表绝不省略。
    local = dataset.get('auto_labeling', {})
    if 'vocabulary' in options and 'vocabulary' not in request['contract']['options']:
        policy = scan_registry()['phoneme_policy']
        vocab = build_vocabulary(policy['phonemes_by_language'], policy['global_phonemes'],
                                 policy['merged_phoneme_groups'])
        if options['vocabulary'] != vocab or 'vocabulary' in local:
            raise ValueError('已发布请求不包含本次指定的自定义词表')
        options = {k: v for k, v in options.items() if k != 'vocabulary'}
    normalized = normalize_options(options, local)
    sources = _sources(dataset)
    if (digest(request['sources']) != digest(sources) or request['stage'] != 'all'
            or request['output_dir'] != target):
        raise ValueError('原录音集合、分组、哈希、阶段或工作根与已发布请求不符')
    preflights = {lang: model_preflight(normalized, language=lang)
                  for lang in sorted({x['language'] for x in sources})}
    contract = {'schema_version': 3, 'dataset': dict(dataset), 'options': normalized,
                'source_files': next(iter(preflights.values()))['source_files'],
                'model_files': {k: v for p in preflights.values() for k, v in p['model_files'].items()},
                'environment': {k: p['environment'] for k, p in preflights.items()}}
    if digest(contract) != request['binding'] or digest(request['contract']) != request['binding']:
        raise ValueError('自动标注合同发生变化：' + ','.join(
            key for key in contract if digest(contract[key]) != digest(request['contract'].get(key))))
    return sources


def published_labels(dataset, options, target):
    """复用已发布的真实标签；保留自动标注的错误和质量拒绝记录。"""
    root = relative_path(target, output=True)
    with exclusive_run(root / '.auto_label.lock'):
        report = json.loads((root / 'report.json').read_bytes())
        if (report.get('test_only') or report.get('partial_run') is not False or report.get('errors')
                or report.get('completed_through') != 'word_note_alignment'
                or not report.get('real_model_inference') or not report.get('accepted_count')):
            raise ValueError('没有完成全部阶段的有效自动标注报告：' + target)
        request_path = relative_path(report['request_path'], output=True)
        expected_path = root / 'runs' / report['binding'][:24] / 'request.json'
        if request_path != expected_path or not request_path.resolve().is_relative_to(root.resolve()):
            raise ValueError('自动标注请求不在当前报告的绑定目录中')
        request = json.loads(request_path.read_bytes())
        if report['binding'] != request['binding']:
            raise ValueError('自动标注报告与请求绑定不符')
        sources = validate_request(dataset, options, target, request)
        raw = report['raw_recordings']
        if len(raw) != len(sources) or any(
                any(row.get(k) != v for k, v in src.items()) for src, row in zip(sources, raw)):
            raise ValueError('原录音身份与报告不符')
        print(json.dumps({'phase': 'published_labels', 'sources': len(raw),
                          'accepted': report['accepted_count'], 'rejected': report['rejected_count'],
                          'binding': report['binding']}), flush=True)
        return report


def progress(event):
    print(json.dumps({**event, 'time': round(time.time(), 3)}, ensure_ascii=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', required=True, choices=('pretrain', 'finetune'))
    parser.add_argument('--cuda-workers', required=True, type=int)
    parser.add_argument('--append', action='store_true', help='预训练追加已核验的完整来源')
    args = parser.parse_args()
    if not 1 <= args.cuda_workers <= 32 or (args.append and args.stage != 'pretrain'):
        parser.error('必须给出 1～32 个 CPU 后处理进程；只有预训练可追加')
    base = Path('data/binary')
    result = pipeline.prepare_registered(stage=args.stage, output_dir=(base / args.stage).as_posix(),
        tables_dir=(base / 'pretrain').as_posix() if args.stage == 'finetune' else None,
        auto_labeler=published_labels, incremental=args.append, cpu_threads=1,
        cuda_workers=args.cuda_workers, progress=progress)
    if result['num_items'] != result['selected_catalogue_items']:
        raise RuntimeError('缓存条目与全量注册清单数量不同')
    progress({'phase': 'complete', **result})


if __name__ == '__main__':
    main()
