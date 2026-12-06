"""新正式声区CPU验收入口，保存UTF-8日志与可审计JSON回执；不启动训练。"""
from __future__ import annotations

import contextlib
from datetime import datetime,timezone
import hashlib
import json
import os
from pathlib import Path
import unittest


def main():
    # 只影响本测试进程，不查询或初始化GPU；不调用训练器或optimizer.step。
    os.environ['CUDA_VISIBLE_DEVICES']=''
    modules=('test.test_registration_independent_v2','test.test_registration_v2_rejection','test.test_registration_v2_export')
    directory=Path('test/registration_v2_receipts');directory.mkdir(exist_ok=True)
    log=directory/'newonly_cpu_tests.log'
    with log.open('w',encoding='utf-8',newline='\n') as handle,contextlib.redirect_stdout(handle),contextlib.redirect_stderr(handle):
        suite=unittest.defaultTestLoader.loadTestsFromNames(modules)
        result=unittest.TextTestRunner(stream=handle,verbosity=2).run(suite)
    files={}
    for root in ('basics','modules','training','preprocessing','deployment','inference','utils','configs','scripts'):
        for path in Path(root).rglob('*'):
            if path.is_file() and path.suffix in ('.py','.yaml','.yml'):
                files[path.as_posix()]=hashlib.sha256(path.read_bytes()).hexdigest()
    receipt={'schema':'chaosinger.registration_newonly_cpu_acceptance.v1','finished_utc':datetime.now(timezone.utc).isoformat(),
        'successful':result.wasSuccessful(),'tests_run':result.testsRun,'failures':len(result.failures),'errors':len(result.errors),
        'skipped':len(result.skipped),'modules':modules,'log':log.as_posix(),'source_sha256':files,
        'scope':'synthetic CPU forward/backward and real ONNX/ORT; no optimizer step, formal data, existing model or cloud work'}
    path=directory/'newonly_cpu_tests.json'
    path.write_text(json.dumps(receipt,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'successful':receipt['successful'],'tests_run':receipt['tests_run'],'failures':receipt['failures'],
        'errors':receipt['errors'],'skipped':receipt['skipped'],'receipt':path.as_posix(),'log':log.as_posix()},ensure_ascii=False))
    if not result.wasSuccessful():
        print(log.read_text(encoding='utf-8')[-7000:])
        raise SystemExit(1)


if __name__=='__main__':main()
