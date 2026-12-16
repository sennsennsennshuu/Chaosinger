"""固定 b9453 的共享库构建、运行库归位与路径安全测试；仅使用 mock 和临时夹具。"""
from pathlib import Path
import io
import json
import os
import stat
import subprocess
import zipfile
from types import SimpleNamespace
import shutil
import unittest
from unittest.mock import patch
from uuid import uuid4
from preprocessing import auto_label_contract, vocal2midi_setup


class LinuxVocalRuntimeSetupTests(unittest.TestCase):
    def setUp(self):
        self.base = Path('work/test_vocal_runtime_setup') / uuid4().hex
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

    def test_cuda_runtime_is_separate_and_requires_the_cuda_library(self):
        """CUDA 构建缺少设备库不能发布；补齐后应绑定目标架构和实际库摘要。"""
        build = self.base / 'llama.cpp-b9453-build-cuda120'
        shutil.copytree(self.build, build)
        (build/'bin/libggml-cpu.so').write_bytes(b'host')
        with patch.object(vocal2midi_setup.sys, 'platform', 'linux'), \
                patch.object(vocal2midi_setup.shutil, 'which', return_value='tool'), \
                patch.object(subprocess, 'check_output', return_value=vocal2midi_setup.CUDA_COMMIT), \
                patch.object(subprocess, 'run') as run:
            with self.assertRaisesRegex(FileNotFoundError, 'libggml-cuda'):
                vocal2midi_setup.prepare_runtime(self.runtime, cuda_arch=120)
            self.assertFalse((self.runtime/'runtime_manifest.json').exists())
            (build/'bin/libggml-cuda.so').write_bytes(b'device')
            report = vocal2midi_setup.prepare_runtime(self.runtime, cuda_arch=120)
        self.assertIn('-DGGML_CUDA=ON', run.call_args_list[0].args[0])
        self.assertEqual(report['backend'], 'cuda')
        self.assertEqual(report['source']['cuda_arch'], 120)
        self.assertIn('libggml-cuda.so', report['library_files'])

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


class RuntimeLocationSetupTests(unittest.TestCase):
    """所有新目标测试都在临时项目根内运行，真实运行库与模型不参与安装。"""

    runtime = Path('checkpoints/vocal2midi2/llama_runtime')
    staging = Path('work/vocal2midi_runtime')

    def setUp(self):
        self.base = Path('work/test_vocal_runtime_setup') / uuid4().hex
        self.base.mkdir(parents=True)
        previous_cwd = Path.cwd()
        # 清理先恢复项目根，再按相对路径删除本次夹具；不接触并行任务的目录。
        self.addCleanup(shutil.rmtree, self.base)
        self.addCleanup(os.chdir, previous_cwd)
        os.chdir(self.base)
        root_patch = patch.object(auto_label_contract, 'PROJECT_ROOT', Path.cwd().resolve())
        root_patch.start()
        self.addCleanup(root_patch.stop)
        self.frozen_model = Path('checkpoints/vocal2midi2/frozen_model.gguf')
        self.frozen_model.parent.mkdir(parents=True)
        self.frozen_model.write_bytes(b'frozen-model-test-placeholder')
        self.guards = []
        # 所有网络与编译入口默认失败，只有单个测试明确提供的 mock 才可放行。
        for owner, name in ((vocal2midi_setup.urllib.request, 'urlopen'),
                            (vocal2midi_setup.urllib.request, 'urlretrieve'),
                            (vocal2midi_setup.subprocess, 'run'),
                            (vocal2midi_setup.subprocess, 'check_output')):
            guard = patch.object(owner, name, side_effect=AssertionError('禁止真实网络或编译'))
            self.guards.append(guard.start())
            self.addCleanup(guard.stop)

    def tearDown(self):
        self.assertEqual(self.frozen_model.read_bytes(), b'frozen-model-test-placeholder')

    def assert_no_external_calls(self):
        for guard in self.guards:
            guard.assert_not_called()

    def windows_archive(self, runtime=None, *, digest='valid', members=None):
        runtime = self.runtime if runtime is None else runtime
        staging = self.staging if runtime == self.runtime else runtime.parent
        staging.mkdir(parents=True, exist_ok=True)
        archive = staging / 'llama-b9453-bin-win-cpu-x64.zip'
        if members is None:
            members = ('llama.dll', 'ggml.dll', 'ggml-base.dll')
        with zipfile.ZipFile(archive, 'w') as package:
            for name in members:
                package.writestr(name, ('unit-library-placeholder:' + name).encode('utf-8'))
        asset = {'name': archive.name, 'browser_download_url': 'https://example.invalid/b9453.zip'}
        if digest is not None:
            asset['digest'] = ('sha256:' + auto_label_contract.sha256_file(archive)
                               if digest == 'valid' else digest)
        return archive, {'assets': [asset]}

    def prepare_windows(self, release, runtime=None):
        runtime = self.runtime if runtime is None else runtime
        with patch.object(vocal2midi_setup.sys, 'platform', 'win32'), \
                patch.object(vocal2midi_setup.urllib.request, 'urlopen',
                             return_value=io.BytesIO(json.dumps(release).encode('utf-8'))):
            return vocal2midi_setup.prepare_runtime(runtime.as_posix())

    def linux_build(self):
        checkout = self.staging / 'llama.cpp-b9453'
        build = self.staging / 'llama.cpp-b9453-build'
        checkout.mkdir(parents=True)
        (build / 'bin').mkdir(parents=True)
        for name in ('libllama.so', 'libggml.so', 'libggml-base.so'):
            (build / 'bin' / name).write_bytes(('unit-library-placeholder:' + name).encode('utf-8'))
        return checkout, build

    def test_documented_windows_target_publishes_manifest_and_keeps_staging_in_artifacts(self):
        archive, release = self.windows_archive()
        report = self.prepare_windows(release)
        manifest = self.runtime / 'runtime_manifest.json'
        self.assertEqual(json.loads(manifest.read_text(encoding='utf-8')), report)
        self.assertEqual(report['llama_cpp_tag'], 'b9453')
        self.assertEqual(report['source']['archive_sha256'], auto_label_contract.sha256_file(archive))
        self.assertEqual(report['verification'], 'build_or_official_release_digest')
        self.assertEqual(set(report['library_files']), {'llama.dll', 'ggml.dll', 'ggml-base.dll'})
        self.assertEqual(manifest.read_bytes(), auto_label_contract.canonical(report) + b'\n')
        self.assertFalse((self.runtime.parent / archive.name).exists())
        self.assertFalse(list(self.runtime.glob('*.tmp')))

    def test_legacy_windows_artifacts_target_still_works(self):
        runtime = Path('work/explicit_runtime/b9453')
        _, release = self.windows_archive(runtime)
        report = self.prepare_windows(release, runtime)
        self.assertEqual(report['backend'], 'cpu')
        self.assertEqual(json.loads((runtime / 'runtime_manifest.json').read_text(encoding='utf-8')), report)

    def test_windows_download_is_mocked_and_stays_in_artifacts(self):
        archive, release = self.windows_archive()
        payload = archive.read_bytes()
        archive.unlink()
        with patch.object(vocal2midi_setup.urllib.request, 'urlretrieve',
                          side_effect=lambda url, path: Path(path).write_bytes(payload)) as retrieve:
            report = self.prepare_windows(release)
        retrieve.assert_called_once_with(release['assets'][0]['browser_download_url'], archive)
        self.assertEqual(report['source']['archive_sha256'], auto_label_contract.sha256_file(archive))

    def test_documented_linux_target_publishes_only_runtime_libraries(self):
        checkout, build = self.linux_build()
        calls = []
        with patch.object(vocal2midi_setup.sys, 'platform', 'linux'), \
                patch.object(vocal2midi_setup.shutil, 'which', return_value='/usr/bin/tool'), \
                patch.object(vocal2midi_setup.subprocess, 'check_output',
                             side_effect=['fixed-tag\n', 'fixed-tag\n']), \
                patch.object(vocal2midi_setup.subprocess, 'run',
                             side_effect=lambda command, **kwargs: calls.append(command)):
            report = vocal2midi_setup.prepare_runtime(self.runtime.as_posix())
        configure, compile_command = calls
        self.assertEqual(configure[configure.index('-S') + 1], checkout.as_posix())
        self.assertEqual(configure[configure.index('-B') + 1], build.as_posix())
        self.assertIn('-DLLAMA_BUILD_APP=OFF', configure)
        self.assertEqual(compile_command[compile_command.index('--target') + 1], 'llama')
        self.assertEqual(compile_command[compile_command.index('-j') + 1], '1')
        self.assertEqual(set(report['library_files']), {'libllama.so', 'libggml.so', 'libggml-base.so'})
        self.assertEqual(json.loads((self.runtime / 'runtime_manifest.json').read_text(encoding='utf-8')), report)

    def test_unapproved_targets_are_rejected_before_network_or_build(self):
        targets = ('', '.', 'checkpoints', 'checkpoints/other/llama_runtime',
                   'checkpoints/vocal2midi2', 'checkpoints/vocal2midi2/model.gguf',
                   'checkpoints/vocal2midi2/llama_runtime/nested',
                   'data/raw/llama_runtime', 'preprocessing/runtime',
                   '../v2/work/runtime', 'work/../checkpoints/vocal2midi2/llama_runtime',
                   'work/child/../runtime',
                   'checkpoints/vocal2midi2/../vocal2midi2/llama_runtime',
                   '/outside/runtime', r'\outside\runtime', r'\\server\share\runtime',
                   r'C:\outside\runtime', r'C:runtime', 'work/runtime:stream',
                   'work/runtime.', 'work/runtime ', 'work/bad\x00runtime',
                   (Path.cwd() / self.runtime).as_posix())
        for target in targets:
            with self.subTest(target=target), self.assertRaises(ValueError):
                vocal2midi_setup.prepare_runtime(target)
        self.assert_no_external_calls()

    def test_windows_separators_are_supported_for_the_exact_target(self):
        _, release = self.windows_archive()
        with patch.object(vocal2midi_setup.sys, 'platform', 'win32'), \
                patch.object(vocal2midi_setup.urllib.request, 'urlopen',
                             return_value=io.BytesIO(json.dumps(release).encode('utf-8'))):
            report = vocal2midi_setup.prepare_runtime(r'checkpoints\vocal2midi2\llama_runtime')
        self.assertEqual(len(report['library_files']), 3)

    def linked_stat(self, linked, *, junction=False):
        original = Path.lstat

        def inspect(path, *args, **kwargs):
            # 用 lstat 夹具覆盖无权限创建 Windows 软链接或 H: 不支持链接的情况。
            if path == linked:
                return SimpleNamespace(st_mode=stat.S_IFDIR if junction else stat.S_IFLNK,
                                       st_file_attributes=0x400 if junction else 0)
            return original(path, *args, **kwargs)

        return patch.object(Path, 'lstat', inspect)

    def test_symlinks_and_junctions_in_every_target_ancestor_are_rejected(self):
        cases = ((self.runtime, Path('checkpoints')),
                 (self.runtime, Path('checkpoints/vocal2midi2')),
                 (self.runtime, self.runtime),
                 (Path('work/explicit/runtime'), Path('work')),
                 (Path('work/explicit/runtime'), Path('work/explicit')),
                 (Path('work/explicit/runtime'), Path('work/explicit/runtime')))
        for runtime, linked in cases:
            for junction in (False, True):
                with self.subTest(linked=linked, junction=junction), \
                        self.linked_stat(linked, junction=junction), self.assertRaises(ValueError):
                    vocal2midi_setup.prepare_runtime(runtime.as_posix())
        self.assert_no_external_calls()

    def test_existing_runtime_file_links_are_rejected_before_network(self):
        self.runtime.mkdir()
        for name in ('llama.dll', 'runtime_manifest.json'):
            for junction in (False, True):
                with self.subTest(name=name, junction=junction), \
                        self.linked_stat(self.runtime / name, junction=junction), \
                        self.assertRaises(ValueError):
                    # 创建普通占位项以使目录扫描可见，再由 lstat 模拟链接本身。
                    (self.runtime / name).write_bytes(b'untouched-placeholder')
                    vocal2midi_setup.prepare_runtime(self.runtime.as_posix())
        self.assert_no_external_calls()

    def test_staging_links_are_rejected_before_network_or_build(self):
        cases = (('win32', Path('work')),
                 ('win32', self.staging),
                 ('win32', self.staging / 'llama-b9453-bin-win-cpu-x64.zip'),
                 ('linux', self.staging / 'llama.cpp-b9453'),
                 ('linux', self.staging / 'llama.cpp-b9453-build'))
        for platform, linked in cases:
            with self.subTest(platform=platform, linked=linked), \
                    patch.object(vocal2midi_setup.sys, 'platform', platform), \
                    self.linked_stat(linked, junction=True), self.assertRaises(ValueError):
                vocal2midi_setup.prepare_runtime(self.runtime.as_posix())
        self.assert_no_external_calls()

    def test_missing_or_wrong_official_digest_preserves_previous_runtime(self):
        self.runtime.mkdir()
        previous = {'llama.dll': b'previous-library', 'runtime_manifest.json': b'{"previous":true}\n'}
        for name, data in previous.items():
            (self.runtime / name).write_bytes(data)
        for digest in (None, 'sha256:' + '0' * 64):
            _, release = self.windows_archive(digest=digest)
            with self.subTest(digest=digest), self.assertRaisesRegex(ValueError, 'SHA'):
                self.prepare_windows(release)
            for name, data in previous.items():
                self.assertEqual((self.runtime / name).read_bytes(), data)
        self.assertEqual(set(p.name for p in self.runtime.iterdir()), set(previous))

    def test_archive_paths_cannot_escape_the_runtime(self):
        for member in ('../model.dll', r'..\model.dll', '/model.dll', 'C:model.dll', 'nested/model.dll'):
            _, release = self.windows_archive(members=(member,))
            with self.subTest(member=member), self.assertRaisesRegex(ValueError, '压缩包'):
                self.prepare_windows(release)
        self.assertFalse((self.runtime / 'runtime_manifest.json').exists())

    def test_linux_build_failure_preserves_previous_runtime_without_fallback(self):
        self.linux_build()
        self.runtime.mkdir()
        previous = {'libllama.so': b'previous-library', 'runtime_manifest.json': b'{"previous":true}\n'}
        for name, data in previous.items():
            (self.runtime / name).write_bytes(data)
        with patch.object(vocal2midi_setup.sys, 'platform', 'linux'), \
                patch.object(vocal2midi_setup.shutil, 'which', return_value='/usr/bin/tool'), \
                patch.object(vocal2midi_setup.subprocess, 'check_output',
                             side_effect=['fixed-tag\n', 'fixed-tag\n']), \
                patch.object(vocal2midi_setup.subprocess, 'run',
                             side_effect=[None, subprocess.CalledProcessError(1, 'cmake')]):
            with self.assertRaises(subprocess.CalledProcessError):
                vocal2midi_setup.prepare_runtime(self.runtime.as_posix())
        for name, data in previous.items():
            self.assertEqual((self.runtime / name).read_bytes(), data)
        self.guards[0].assert_not_called()
        self.guards[1].assert_not_called()

    def test_missing_linux_toolchain_does_not_download_or_publish(self):
        with patch.object(vocal2midi_setup.sys, 'platform', 'linux'), \
                patch.object(vocal2midi_setup.shutil, 'which', return_value=None):
            with self.assertRaisesRegex(RuntimeError, '构建需要'):
                vocal2midi_setup.prepare_runtime(self.runtime.as_posix())
        self.assertFalse((self.runtime / 'runtime_manifest.json').exists())
        self.assert_no_external_calls()

    def test_failed_atomic_manifest_replace_preserves_previous_file_and_cleans_temp(self):
        self.runtime.mkdir()
        manifest = self.runtime / 'runtime_manifest.json'
        manifest.write_bytes(b'{"previous":true}\n')
        with patch.object(vocal2midi_setup.os, 'replace', side_effect=OSError('mock replace failure')):
            with self.assertRaisesRegex(OSError, 'mock replace failure'):
                vocal2midi_setup._atomic_runtime_bytes(manifest, b'{"new":true}\n')
        self.assertEqual(manifest.read_bytes(), b'{"previous":true}\n')
        self.assertEqual(list(self.runtime.iterdir()), [manifest])

    def test_runtime_writer_cannot_write_other_checkpoints_or_original_data(self):
        for path in ('checkpoints/vocal2midi2/model.gguf', 'checkpoints/other/llama.dll',
                     'data/raw/llama.dll', '../outside/llama.dll'):
            with self.subTest(path=path), self.assertRaises(ValueError):
                vocal2midi_setup._atomic_runtime_bytes(Path(path), b'forbidden')
        self.assert_no_external_calls()

    def test_common_output_contract_remains_artifacts_only(self):
        with self.assertRaises(ValueError):
            auto_label_contract.relative_path(self.runtime, output=True)
        with self.assertRaises(ValueError):
            auto_label_contract.atomic_json(self.runtime / 'runtime_manifest.json', {'forbidden': True})
        self.assertFalse(self.runtime.exists())

    def test_wrong_working_directory_is_rejected_before_network(self):
        with patch.object(Path, 'cwd', return_value=Path('other_project')), self.assertRaises(RuntimeError):
            vocal2midi_setup.prepare_runtime(self.runtime.as_posix())
        self.assert_no_external_calls()


if __name__=='__main__':
    unittest.main(verbosity=2)
