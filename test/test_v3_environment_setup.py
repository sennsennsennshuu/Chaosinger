"""环境安装可在无卡模式完成，CUDA资源验收必须由调用者明确选择。"""
from __future__ import annotations

from pathlib import Path
import shutil
import unittest
from unittest.mock import patch
from uuid import uuid4

from scripts import setup_env


class EnvironmentSetupTests(unittest.TestCase):
    def setUp(self):
        self.root = (Path('artifacts/test_environment_setup') / uuid4().hex).resolve()
        (self.root / 'env').mkdir(parents=True)
        (self.root / 'env/pyvenv.cfg').write_text('version = 3.12.3\n', encoding='utf-8')
        self.addCleanup(shutil.rmtree, self.root)

    def prepare(self, arguments):
        # 不在单测下载依赖或切换显卡。这里只验证公开安装入口最终选择的资源门禁，
        # 真正的pip check、Python导入和无卡运行另在云端独立环境执行。
        commands = []
        with patch.object(setup_env, 'ROOT', self.root), \
                patch.object(Path, 'cwd', return_value=self.root), \
                patch.object(setup_env.subprocess, 'check_output', return_value='3.12\n'), \
                patch.object(setup_env, 'run', side_effect=lambda value: commands.append(value)):
            setup_env.main(arguments)
        return commands

    def test_no_card_preparation_does_not_require_cuda_or_train(self):
        commands = self.prepare([])
        self.assertEqual(commands[-2][-3:], ['-m', 'pip', 'check'])
        self.assertEqual(commands[-1][-3:], ['-B', '-m', 'scripts.doctor'])
        self.assertFalse(any('scripts.train' in command for command in commands))

    def test_explicit_gpu_acceptance_still_executes_cuda_gate(self):
        commands = self.prepare(['--check-cuda'])
        self.assertEqual(commands[-1][-4:], ['-B', '-m', 'scripts.doctor', '--check-cuda'])

    def test_failed_mirrors_do_not_claim_environment_success(self):
        import subprocess
        calls = []
        def fail_install(command):
            calls.append(command)
            if 'install' in command:
                raise subprocess.CalledProcessError(1, command)
        with patch.object(setup_env, 'ROOT', self.root), \
                patch.object(Path, 'cwd', return_value=self.root), \
                patch.object(setup_env.subprocess, 'check_output', return_value='3.12\n'), \
                patch.object(setup_env, 'run', side_effect=fail_install):
            with self.assertRaisesRegex(RuntimeError, '依赖安装均失败'):
                setup_env.main([])
        self.assertEqual(len(calls), 2)
        self.assertFalse(any('scripts.doctor' in command for command in calls))


if __name__ == '__main__':
    unittest.main(verbosity=2)
