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
    suite = unittest.defaultTestLoader.discover('test', pattern='test_v3_*.py', top_level_dir='.')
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
