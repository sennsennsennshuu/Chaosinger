"""Linux b9453只构建推理共享库，并在不匹配的固定源码下提前拒绝。"""
from pathlib import Path
import json
import shutil
import unittest
from unittest.mock import patch
from uuid import uuid4
from preprocessing import vocal2midi_setup


class LinuxVocalRuntimeSetupTests(unittest.TestCase):
    def setUp(self):
        self.base = Path('artifacts/test_vocal_runtime_setup') / uuid4().hex
        self.runtime = self.base / 'b9453'
        self.checkout = self.base / 'llama.cpp-b9453'
        self.build = self.base / 'llama.cpp-b9453-build'
        self.checkout.mkdir(parents=True)
        (self.build/'bin').mkdir(parents=True)
        for name in ('libllama.so', 'libggml.so', 'libggml-base.so'):
            (self.build/'bin'/name).write_bytes(('unit-library-placeholder:' + name).encode())
        self.addCleanup(shutil.rmtree, self.base)

    def test_only_required_library_targets_and_fixed_source_are_published(self):
        calls = []
        with patch.object(vocal2midi_setup.sys, 'platform', 'linux'), \
                patch.object(vocal2midi_setup.shutil, 'which', return_value='/usr/bin/tool'), \
                patch.object(vocal2midi_setup.subprocess, 'check_output', side_effect=['fixed-tag\n','fixed-tag\n']), \
                patch.object(vocal2midi_setup.subprocess, 'run', side_effect=lambda command, **kw: calls.append(command)):
            report = vocal2midi_setup.prepare_runtime(self.runtime.as_posix())
        configure, build = calls
        self.assertIn('-DLLAMA_BUILD_APP=OFF', configure)
        self.assertEqual(build[build.index('--target')+1], 'llama')
        self.assertEqual(build[build.index('-j')+1], '1')
        self.assertEqual(report['source']['tag'], 'b9453')
        self.assertEqual(report['backend'], 'cpu')
        self.assertEqual(len(report['library_files']), 3)
        manifest = json.loads((self.runtime/'runtime_manifest.json').read_text(encoding='utf-8'))
        self.assertEqual(manifest, report)

    def test_mismatched_tag_stops_before_cmake_or_library_publication(self):
        with patch.object(vocal2midi_setup.sys, 'platform', 'linux'), \
                patch.object(vocal2midi_setup.shutil, 'which', return_value='/usr/bin/tool'), \
                patch.object(vocal2midi_setup.subprocess, 'check_output', side_effect=['wrong-head\n','fixed-tag\n']), \
                patch.object(vocal2midi_setup.subprocess, 'run') as run:
            with self.assertRaisesRegex(ValueError, 'b9453 tag'):
                vocal2midi_setup.prepare_runtime(self.runtime.as_posix())
        run.assert_not_called()
        self.assertFalse((self.runtime/'runtime_manifest.json').exists())

    def test_parallelism_is_explicit_and_rejects_invalid_values(self):
        # 不能把CPU核数当作内存许可，也不能用0/bool静默交给无限并发构建。
        for value in (0, -1, True, 1.5):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, 'build_jobs'):
                vocal2midi_setup.prepare_runtime(self.runtime.as_posix(), build_jobs=value)
        calls = []
        with patch.object(vocal2midi_setup.sys, 'platform', 'linux'), \
                patch.object(vocal2midi_setup.shutil, 'which', return_value='/usr/bin/tool'), \
                patch.object(vocal2midi_setup.subprocess, 'check_output', side_effect=['fixed-tag\n','fixed-tag\n']), \
                patch.object(vocal2midi_setup.subprocess, 'run', side_effect=lambda command, **kw: calls.append(command)):
            vocal2midi_setup.prepare_runtime(self.runtime.as_posix(), build_jobs=3)
        self.assertEqual(calls[-1][calls[-1].index('-j')+1], '3')

    def test_missing_toolchain_is_not_replaced_by_other_abi(self):
        with patch.object(vocal2midi_setup.sys, 'platform', 'linux'), \
                patch.object(vocal2midi_setup.shutil, 'which', return_value=None), \
                patch.object(vocal2midi_setup.subprocess, 'run') as run:
            with self.assertRaisesRegex(RuntimeError, '构建需要'):
                vocal2midi_setup.prepare_runtime(self.runtime.as_posix())
        run.assert_not_called()


if __name__=='__main__':
    unittest.main(verbosity=2)
