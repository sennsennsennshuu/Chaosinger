"""以当前PyTorch源码重放正式大图的冻结输入，绑定既有ORT证据。

本入口只做eval前向；不更新参数、不在5060执行大模型训练、不重复写出多GB
ONNX。正式图当时以固定种子初始化，因此可在CPU逐组件重建同一模型，并用
包内同源输入逐输出核验。源码或配置变化后，旧重放回执不能继续签收。
"""
from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import time

import numpy as np
import torch

from basics.config import PROJECT_ROOT, load_config
from deployment.contracts import read_json, sha256_file
from deployment.onnx import _outputs, require_production_model
from deployment.ort_runtime import load_package
from deployment.split_onnx import VarianceGraph, AcousticGraph, VocoderGraph
from modules.neural.split import VarianceSinger, AcousticSinger
from modules.neural.acoustic_waveform import FrozenVocoder
from utils.checkpoint import atomic_json


def math_sources():
    """完整数学实现及图封装摘要；训练调度与新数据目录不伪装成已验收图内容。"""
    paths = [PROJECT_ROOT/'basics/config.py', PROJECT_ROOT/'basics/contract.py',
             PROJECT_ROOT/'basics/masking.py', PROJECT_ROOT/'basics/vocal_outputs.py',
             PROJECT_ROOT/'deployment/split_onnx.py', PROJECT_ROOT/'deployment/onnx.py']
    for directory in ('modules/neural', 'modules/nsf_hifigan'):
        paths.extend((PROJECT_ROOT/directory).glob('*.py'))
    return {path.relative_to(PROJECT_ROOT).as_posix(): sha256_file(path) for path in sorted(paths)}


def replay(task):
    """用真实768d模型在CPU逐输出比较；随机结构结果不代表已训练权重或音质。"""
    before = math_sources()
    # 包目录来自正式交付回执；新合同可独立导出到新目录，不能重放旧<PAD>图。
    delivery = read_json(PROJECT_ROOT/'artifacts/v3_gates/onnx_production.json')
    directory, manifest, _ = load_package(delivery['models'][task]['package'], task)
    reference = read_json(directory/'torch_reference.json')
    if sha256_file(directory/reference['arrays']) != reference['arrays_sha256']:
        raise RuntimeError('冻结输入输出数组变化，不能重放')
    config = load_config('configs/variance.yaml' if task == 'variance' else 'configs/acoustic.yaml')
    if vars(config.model) != manifest['model_config'] or config.audio != manifest['audio']:
        raise RuntimeError('当前模型或音频配置不等于该正式图')
    torch.set_num_threads(4)
    torch.manual_seed(20261208)
    started = time.perf_counter()
    cls = VarianceSinger if task == 'variance' else AcousticSinger
    model = cls(config, 500, 20, 3).eval()
    require_production_model(model)
    if task == 'vocoder':
        graph = VocoderGraph(FrozenVocoder(Path(config.vocoder_checkpoint)), model.wave_source).eval()
    else:
        graph = (VarianceGraph(model) if task == 'variance' else AcousticGraph(model)).eval()
    cases = []
    with np.load(directory/reference['arrays'], allow_pickle=False) as arrays:
        for index, geometry in enumerate(reference['cases']):
            values = {name: torch.from_numpy(arrays[f'case{index}/input/{name}'].copy())
                      for name in graph.input_names}
            actual = _outputs(graph, values)
            errors = {}
            for name, value in zip(graph.output_names, actual, strict=True):
                observed = value.detach().cpu().numpy()
                expected = arrays[f'case{index}/output/{name}']
                if observed.shape != expected.shape or observed.dtype != expected.dtype:
                    raise RuntimeError('源码重放输出形状或类型不同：' + name)
                if observed.dtype.kind in 'biu':
                    np.testing.assert_array_equal(observed, expected, err_msg=name)
                else:
                    np.testing.assert_allclose(observed, expected, atol=reference['atol'],
                                               rtol=reference['rtol'], err_msg=name)
                errors[name] = float(np.max(np.abs(observed.astype('float64') - expected), initial=0.))
            cases.append({**geometry, 'max_absolute_error': max(errors.values(), default=0.)})
    del graph, model
    gc.collect()
    if math_sources() != before:
        raise RuntimeError('重放期间数学源码发生变化，需重新验收')
    report = {'schema_version': 3, 'passed': True, 'task': task,
              'manifest_sha256': sha256_file(directory/'manifest.json'),
              'reference_sha256': sha256_file(directory/'torch_reference.json'),
              'math_sources': before, 'cases': cases, 'seconds': time.perf_counter() - started,
              'device': 'cpu', 'optimizer_updates': 0,
              'scope': 'same_seed_current_source_forward_only; no_quality_or_training_claim'}
    atomic_json(PROJECT_ROOT/'artifacts/v3_gates'/('source_replay_' + task + '.json'), report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task', choices=('variance', 'acoustic', 'vocoder', 'all'), default='all')
    args = parser.parse_args(argv)
    tasks = ('variance', 'acoustic', 'vocoder') if args.task == 'all' else (args.task,)
    for task in tasks:
        report = replay(task)
        print(json.dumps({key: value for key, value in report.items() if key != 'math_sources'},
                         ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
