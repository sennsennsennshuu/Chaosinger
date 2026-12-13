"""正式384d单文件三图验收：逐组件导出，不创建随机PT备份。

显式CLI才执行重型门禁，普通unittest discovery不触发GPU或正式图导出。
"""
from __future__ import annotations
import argparse
import gc
import json
import os
from pathlib import Path
import subprocess
import time
import unittest
import torch

from basics.config import load_config
from basics.phonemes import vocabulary_size, DEFAULT_DICTIONARIES
from deployment.speakers import validate_deployment_tables
from deployment.contracts import read_json, relative_path, sha256_file
from deployment.onnx import (export_model, require_production_model,
                             PRODUCTION_STRUCTURE, PRODUCTION_BENCHMARK_COUNTS)
from modules.neural.split import VarianceSinger, AcousticSinger
from test.test_v3_runtime import ort_interpreter


def production_tables():
    """500 个真实行、502 个键；保留参考参数计数并覆盖跨语种合并链路。

    AP/SP 全局独占，zh:a、ja:a、en:aa 是真实词典中存在的音素；两个重叠声明
    必须经传递闭包共享 ID=4。其它 gate_p 仅用于固定规模的工程结构夹具。
    """
    return validate_deployment_tables({
        'vocabulary': {'<pad>': 0, 'AP': 1, 'SP': 2, 'zh:b': 3, 'zh:a': 4,
            **{f'zh:gate_p{i}': i for i in range(5, 500)}, 'ja:a': 4, 'en:aa': 4},
        'speakers': {f'gate_s{i}': i for i in range(20)}, 'languages': {'zh': 0, 'en': 1, 'ja': 2},
        'vocab_size': 500, 'global_phonemes': ['AP', 'SP'],
        'dictionary_sha256': {name:sha256_file(name) for name in DEFAULT_DICTIONARIES.values()},
        'merged_phoneme_groups': [['zh:a', 'ja:a'], ['ja:a', 'en:aa']]})


def validate_production_vocabulary_package(package, task):
    """从真实图、SHA清单和JSON配套文件检查新合同，拒绝复用旧<PAD>图。

    load_package 会按路径运行完整 ONNX checker 并验证图内表摘要；不能以构造器
    接受500行、或给旧manifest追加元数据代替本次新导出与实际ORT数值重放。
    """
    from deployment.ort_runtime import load_package
    directory, manifest, _ = load_package(package, task)
    expected = production_tables()
    for name, value in expected.items():
        if manifest.get(name) != value:
            raise RuntimeError('正式组件不属于当前共享词表夹具：' + name)
    if vocabulary_size(manifest['vocabulary']) != 500 or len(manifest['vocabulary']) <= 500:
        raise RuntimeError('正式门禁必须覆盖键数大于500但唯一ID仍为500的真实导出')
    required = {'config.yaml'} if task == 'vocoder' else {'phonemes.json', 'phonemes.meta.json', 'tables.json', 'config.yaml', 'base.emb'}
    if not required <= manifest['files'].keys():
        raise RuntimeError('正式门禁缺少被SHA覆盖的音素配套元数据')
    expected_count = PRODUCTION_BENCHMARK_COUNTS.get(task)
    if expected_count is not None and manifest.get('parameter_count') != expected_count:
        raise RuntimeError('正式模型参数量不等于384d全独立FFN4参考计数')
    expected_config = load_config('configs/variance.yaml' if task == 'variance' else 'configs/acoustic.yaml')
    if (manifest.get('production_architecture') is not True
            or manifest.get('model_config') != vars(expected_config.model)
            or any(manifest['model_config'].get(key) != value
                   for key, value in PRODUCTION_STRUCTURE.items())):
        raise RuntimeError('正式图不是当前唯一384d配置')
    # 路径式完整checker已由load_package实际执行。正式门禁验证默认内联序列化，
    # 显式external-data的通用能力另由小模型真实导出测试覆盖。
    size = (directory/'model.onnx').stat().st_size
    minimum = 1_000_000 if task == 'vocoder' else 450_000_000
    if manifest.get('external_data') != [] or not minimum < size < 2**31:
        raise RuntimeError('正式384d三图必须为合法且小于2GiB的单文件model.onnx')
    return directory, manifest


def run_component(task, output_root='artifacts/v3_gates/onnx_production_384d'):
    root=relative_path(output_root,output=True)
    root.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(4)
    torch.manual_seed(20261208)
    tables=production_tables()
    package=(root/task).relative_to(Path(__file__).resolve().parents[1]).as_posix()
    if not (root/task).exists():
        config=load_config('configs/variance.yaml' if task=='variance' else 'configs/acoustic.yaml')
        cls=VarianceSinger if task=='variance' else AcousticSinger
        print(json.dumps({'stage':'construct','task':task},ensure_ascii=False),flush=True)
        model=cls(config,vocabulary_size(tables['vocabulary']),20,3).eval()
        count=require_production_model(model)
        print(json.dumps({'stage':'export','task':task,'parameter_count':count,
                          'parameter_bytes':sum(p.numel()*p.element_size() for p in model.parameters())}),flush=True)
        vocoder=None
        if task=='vocoder':
            from modules.neural.acoustic_waveform import FrozenVocoder
            vocoder=FrozenVocoder(Path(config.vocoder_checkpoint)).eval()
        manifest=export_model(model,package,task=task,vocoder=vocoder,external_weights=False,
                              training_step=0,**tables)
        del model,vocoder
        gc.collect()
    else:
        manifest=read_json(root/task/'manifest.json')
    _, manifest = validate_production_vocabulary_package(package, task)
    # CPU同样必须在当前包上真实重放，不把已有目录当作CPU已经通过的证据。
    cpu_output=(root/(task+'_cpu.json')).relative_to(Path(__file__).resolve().parents[1]).as_posix()
    cpu_result=subprocess.run([ort_interpreter(),'-B','-m','deployment.ort_validate',
        '--package',package,'--output',cpu_output,'--provider','cpu'],capture_output=True,
        env={**os.environ,'PYTHONUTF8':'1','PYTHONDONTWRITEBYTECODE':'1'},timeout=1800)
    (root/(task+'_cpu.stdout.txt')).write_bytes(cpu_result.stdout)
    (root/(task+'_cpu.stderr.txt')).write_text(cpu_result.stderr.replace(b'\x00',b'').decode('utf-8',errors='replace'),encoding='utf-8')
    if cpu_result.returncode or not read_json(root/(task+'_cpu.json')).get('success'):
        raise RuntimeError('当前正式组件CPU重放失败：' + task)
    external_bytes=sum((root/task/name).stat().st_size for name in manifest['external_data'])
    status={'cpu':True,'cuda':False,'external_data':manifest['external_data'],
        'onnx_serialization':'inline','model_bytes':(root/task/'model.onnx').stat().st_size,
        'parameter_bytes':manifest['parameter_bytes'],'external_data_bytes':external_bytes,
        'parameter_count':manifest['parameter_count'],'package':package,
        'manifest_sha256':sha256_file(root/task/'manifest.json'),
        'tables_sha256':manifest['tables_sha256'],'vocab_size':manifest['vocab_size'],
        'vocabulary_keys':len(manifest['vocabulary']),'global_phonemes':manifest['global_phonemes'],
        'merged_phoneme_groups':manifest['merged_phoneme_groups'],
        'cpu_report':cpu_output,'cpu_report_sha256':sha256_file(root/(task+'_cpu.json')),
        'scope':'random_initialized_384d_engineering_gate; no_training_or_audio_quality_claim'}
    (root/(task+'_status.json')).write_text(json.dumps(status,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'stage':'cuda','task':task,'external_data_bytes':external_bytes}),flush=True)
    output=(root/(task+'_cuda.json')).relative_to(Path(__file__).resolve().parents[1]).as_posix()
    result=subprocess.run([ort_interpreter(),'-B','-m','deployment.ort_validate',
        '--package',package,'--output',output,'--provider','cuda'],capture_output=True,
        env={**os.environ,'PYTHONUTF8':'1','PYTHONDONTWRITEBYTECODE':'1'},timeout=1800)
    (root/(task+'_cuda.stdout.txt')).write_bytes(result.stdout)
    (root/(task+'_cuda.stderr.txt')).write_text(result.stderr.replace(b'\x00',b'').decode('utf-8',errors='replace'),encoding='utf-8')
    if result.returncode:
        raise RuntimeError(f'{task}CUDA门禁失败，请查看{root.name}/{task}_cuda.stderr.txt')
    report=read_json(root/(task+'_cuda.json'))
    if not report['success'] or report['profile']['cuda_nodes']<1 or report['profile']['cpu_compute_nodes']!=0:
        raise RuntimeError('CUDA收据缺少实际GPU节点或出现CPU节点')
    status.update(cuda=True,profile={key:value for key,value in report['profile'].items()
                  if key!='cpu_metadata_audit'},cuda_report=output)
    (root/(task+'_status.json')).write_text(json.dumps(status,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'stage':'complete','task':task,'status':status},ensure_ascii=False),flush=True)
    return status


def finish_receipt(output_root='artifacts/v3_gates/onnx_production_384d'):
    root=relative_path(output_root,output=True)
    models={task:read_json(root/(task+'_status.json')) for task in ('variance','acoustic','vocoder')}
    if not all(value['cpu'] and value['cuda'] and value.get('external_data') == []
               and value.get('onnx_serialization') == 'inline' for value in models.values()):
        raise RuntimeError('三图CPU/CUDA/单文件序列化尚未全部通过，禁止passed=true')
    from deployment.ort_runtime import load_package
    for task,status in models.items():
        directory,manifest=validate_production_vocabulary_package(status['package'],task)
        cpu_report=read_json(root/(task+'_cpu.json'))
        if (not cpu_report.get('success') or cpu_report.get('manifest_sha256') != status['manifest_sha256']
                or sha256_file(root/(task+'_cpu.json')) != status.get('cpu_report_sha256')
                or status.get('tables_sha256') != manifest['tables_sha256']):
            raise RuntimeError('CPU/共享词表报告不属于当前正式新图')
        if sha256_file(directory/'manifest.json')!=status['manifest_sha256']:
            raise RuntimeError('组件在验真后被修改，不能签发passed收据')
        report_path=root/(task+'_cuda.json')
        report=read_json(report_path)
        if (report['manifest_sha256']!=status['manifest_sha256'] or not report['success']
                or report['profile']['cuda_nodes']<1 or report['profile']['cpu_compute_nodes']!=0):
            raise RuntimeError('CUDA报告不属于当前组件或未通过实际计算审计')
        status['profile']={key:value for key,value in report['profile'].items() if key!='cpu_metadata_audit'}
        status['cuda_report']=report_path.relative_to(Path(__file__).resolve().parents[1]).as_posix()
        status['cuda_report_sha256']=sha256_file(report_path)
        if status.get('model_bytes') != (directory/'model.onnx').stat().st_size:
            raise RuntimeError('正式单文件图大小在验真后改变')
    suite={'schema_version':3,'interface':'chaosinger.v3.onnx.v1',
        'components':{task:{'directory':task,'manifest_sha256':status['manifest_sha256']}
                      for task,status in models.items()},'cuda_verified':True,
        'validation_scope':'random_structure_engineering_only'}
    (root/'suite.json').write_text(json.dumps(suite,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    receipt={'passed':True,'schema_version':3,'interface':'chaosinger.v3.onnx.v1','models':models,
             'scope':'random_initialized_384d_engineering_gate_only'}
    path=relative_path('artifacts/v3_gates/onnx_production.json',output=True)
    path.write_text(json.dumps(receipt,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    return receipt


class ProductionVocabularyFixtureTests(unittest.TestCase):
    def test_five_hundred_unique_rows_have_more_than_five_hundred_keys(self):
        tables = production_tables()
        self.assertEqual(vocabulary_size(tables['vocabulary']), 500)
        self.assertEqual(len(tables['vocabulary']), 502)
        self.assertEqual(tables['vocabulary']['<pad>'], 0)
        self.assertEqual(tables['vocabulary']['AP'], 1)
        self.assertEqual(tables['vocabulary']['SP'], 2)
        self.assertEqual({tables['vocabulary'][key] for key in ('zh:a','ja:a','en:aa')}, {4})
        self.assertEqual(len(tables['merged_phoneme_groups']), 2)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description='正式384d单文件导出与严格CUDA数值门禁')
    parser.add_argument('--component',choices=('variance','acoustic','vocoder','finish'),required=True)
    parser.add_argument('--output-root',default='artifacts/v3_gates/onnx_production_384d')
    arguments=parser.parse_args()
    if arguments.component=='finish':
        print(json.dumps(finish_receipt(arguments.output_root),ensure_ascii=False,indent=2))
    else:
        run_component(arguments.component,arguments.output_root)
