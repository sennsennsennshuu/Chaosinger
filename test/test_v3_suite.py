"""执行v3完整单元门禁，逐项记录成功、失败和跳过，避免把skip算作通过。"""
from __future__ import annotations

import json
from pathlib import Path
import unittest

from utils.checkpoint import atomic_json


class GateResult(unittest.TextTestResult):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.passed_ids = []

    def addSuccess(self, test):
        self.passed_ids.append(test.id())
        super().addSuccess(test)


def main():
    discovered = unittest.defaultTestLoader.discover('test', pattern='test_v3_*.py', top_level_dir='.')
    def cases(suite):
        for entry in suite:
            if isinstance(entry, unittest.TestSuite):
                yield from cases(entry)
            else:
                yield entry
    # ONNX 预处理准入依赖 RMVPE 的真实等价收据。冷启动先执行 RMVPE 并完成
    # tearDownClass 封口，再执行消费者；不把尚未生成的收据当成已验收输入。
    ordered = list(cases(discovered))
    ordered.sort(key=lambda test: 0 if test.id().startswith('test.test_v3_rmvpe.') else 1)
    suite = unittest.TestSuite(ordered)
    runner = unittest.TextTestRunner(verbosity=2, resultclass=GateResult)
    result = runner.run(suite)
    document = {'schema_version': 3, 'passed': result.wasSuccessful(),
                'tests_run': result.testsRun, 'passed_count': len(result.passed_ids),
                'successes': result.passed_ids,
                'skipped': [{'test': test.id(), 'reason': reason} for test, reason in result.skipped],
                'failures': [{'test': test.id(), 'traceback': details} for test, details in result.failures],
                'errors': [{'test': test.id(), 'traceback': details} for test, details in result.errors]}
    atomic_json(Path('artifacts/v3_gates/unit_summary.json'), document)
    print(json.dumps({key: document[key] for key in ('passed', 'tests_run', 'passed_count')},
                     ensure_ascii=False), flush=True)
    return 0 if document['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
