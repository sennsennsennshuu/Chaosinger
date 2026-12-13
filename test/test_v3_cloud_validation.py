"""G.1～G.7云端非重型复验：只读扫描、单元门禁，不提取全库、不启动训练。

必须从已同步项目根显式执行本模块。输出独立JSON；测试stdout/stderr写日志，
防止模型/框架诊断污染机器可读回执。冻结模型只做doctor文件身份核验。
"""
from __future__ import annotations
import argparse
import contextlib
import io
import json
import os
from pathlib import Path
import time
import unittest

# 不枚举真实原音、ASR大模型、GPU训练或多worker恢复，适配无卡2GiB云端。
MODULES = (
    'test.test_v3_config', 'test.test_v3_optimizer', 'test.test_v3_phoneme_contract',
    'test.test_v3_preprocessing_registry', 'test.test_v3_cache_stage',
    'test.test_v3_cache_incremental', 'test.test_v3_cache_preparation_incremental',
    'test.test_v3_neighbors', 'test.test_v3_flexible_slicing', 'test.test_v3_loudness',
    'test.test_v3_binary_data_dir', 'test.test_v3_vocal_runtime_setup',
    'test.test_v3_state_jitter', 'test.test_v3_vr_separator',
    'test.test_v3_cloud_sync', 'test.test_v3_cloud_unpack', 'test.test_v3_cloud_vr_assets',
)


class CloudValidationScopeTests(unittest.TestCase):
    def test_cloud_scope_has_no_heavy_original_or_formal_gpu_module(self):
        self.assertEqual(len(MODULES),len(set(MODULES)))
        for name in MODULES:
            self.assertTrue(name.startswith('test.test_v3_'))
            self.assertFalse(any(word in name for word in ('onnx_production','preprocessing_real','training_real','coupled_endpoint')))


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',default='artifacts/cloud_sync/g20261209_validation.json')
    args=parser.parse_args(argv)
    from basics.config import PROJECT_ROOT, artifact_path
    from scripts.doctor import main as doctor
    from preprocessing.dataset_registry import scan_registry,select_registered
    from training.runner import source_identity
    from utils.checkpoint import atomic_json
    if Path.cwd().resolve()!=PROJECT_ROOT:
        raise RuntimeError('请从已同步项目根执行云端复验')
    output=artifact_path(args.output);output.parent.mkdir(parents=True,exist_ok=True)
    report={'schema_version':3,'passed':False,'training_started':False,
            'source_identity':source_identity(),'started_epoch_seconds':time.time()}
    try:
        captured=io.StringIO()
        with contextlib.redirect_stdout(captured):
            report['doctor']=doctor([])
            registry=scan_registry()
            report['scan']={'config_sha256':registry['config_sha256'],
                'discovered_count':registry['discovered_count'],'registered_count':registry['registered_count'],
                'by_stage':{stage:[{'name':x['name'],'dataset_name':x['dataset_name'],
                                   'label_mode':x['label_mode'],'quality_tier':x['quality_tier']}
                                  for x in select_registered(registry,stage=stage)]
                            for stage in ('pretrain','finetune')}}
        output.with_suffix('.diagnostics.log').write_text(captured.getvalue(),encoding='utf-8')
        import torch
        torch.set_num_threads(1)
        # 显式不启用真实VR大模型；真实VR本地回执由签名验收绑定，云端只跑安全轻量回归。
        os.environ.pop('CHAOSINGER_RUN_REAL_VR',None)
        suite=unittest.defaultTestLoader.loadTestsFromNames(MODULES)
        log=output.with_suffix('.tests.log')
        with log.open('w',encoding='utf-8') as stream,contextlib.redirect_stdout(stream),contextlib.redirect_stderr(stream):
            result=unittest.TextTestRunner(stream=stream,verbosity=2).run(suite)
        report['tests']={'modules':list(MODULES),'tests_run':result.testsRun,
            'passed_count':result.testsRun-len(result.failures)-len(result.errors)-len(result.skipped),
            'skipped':[{'test':x.id(),'reason':why} for x,why in result.skipped],
            'failures':[{'test':x.id(),'traceback':why} for x,why in result.failures],
            'errors':[{'test':x.id(),'traceback':why} for x,why in result.errors]}
        if not result.wasSuccessful():raise RuntimeError('云端非重型回归失败，查看配套tests.log')
        if source_identity()!=report['source_identity']:raise RuntimeError('云端复验期间源码变化')
        report['passed']=True
    except BaseException as error:
        report['failure']={'type':type(error).__name__,'message':str(error)}
        raise
    finally:
        report['ended_epoch_seconds']=time.time()
        atomic_json(output,report)
        print(json.dumps({key:report.get(key) for key in ('passed','source_identity','failure','training_started')},ensure_ascii=False),flush=True)
    return report

if __name__=='__main__':main()
