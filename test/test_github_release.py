"""公开打包的路径、机密阻断与真实 Git 忽略规则检查，不读取私人语料或权重。"""
from __future__ import annotations

import hashlib
from pathlib import Path
import tempfile
import unittest
import zipfile

from scripts.prepare_github import (CONFIG_FILES, DIRECTORY_MARKERS, EXTRA_FILES, ROOT_FILES, audit_files,
    copy_snapshot, git_candidates, private_destination, public_path, write_archive)


class GithubReleaseTests(unittest.TestCase):
    def setUp(self):
        """所有夹具位于项目实际 test 目录，结束时只回收本次唯一临时目录。"""
        parent = Path('test/.tmp')
        parent.mkdir(parents=True, exist_ok=True)
        self.temporary = tempfile.TemporaryDirectory(dir=parent, prefix='github_release_')
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name).resolve()

    def fixture(self):
        names = sorted(ROOT_FILES | CONFIG_FILES | EXTRA_FILES)
        for name in names:
            target = self.root / name
            target.parent.mkdir(parents=True, exist_ok=True)
            content = '' if name in DIRECTORY_MARKERS else (
                '"""公开夹具。"""\n' if target.suffix == '.py' else '公开夹具\n')
            target.write_text(content, encoding='utf-8')
        return names

    def test_model_renames_and_private_paths_cannot_enter_public_allowlist(self):
        for name in ('artifacts/model.onnx', 'checkpoints/parent.pt', 'modules/model.onnx',
                     'modules/artifacts/model.py', 'modules/bundles/cache.py',
                     'runtime/library.whl', 'configs/datasets.yaml', 'TODO.md',
                     'artifacts/private.txt', 'checkpoints/.gitkeep/model.py',
                     'data/nested/.gitkeep',
                     '../modules/foo.py', '/modules/foo.py', 'modules\\foo.py'):
            with self.subTest(name=name):
                self.assertFalse(public_path(name))
        self.assertTrue(public_path('modules/neural/split.py'))
        self.assertTrue(public_path('configs/dataset.yaml'))
        for name in DIRECTORY_MARKERS:
            self.assertTrue(public_path(name))

    def test_real_git_ignore_excludes_assets_and_local_reports(self):
        (self.root / '.gitignore').write_bytes(Path('.gitignore').read_bytes())
        for name in ('modules/example.py', 'scripts/setup_env.ps1', 'artifacts/model.onnx',
                     'modules/neural/model.pt', 'test/artifacts/old.py',
                     'configs/datasets.yaml', 'samples/score.json', 'runtime/local.whl',
                     '.maintenance/credential.json', 'env/site.py', 'docs/history.md',
                     'test/test_github_release.py', 'configs/dataset.yaml', *DIRECTORY_MARKERS):
            target = self.root / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text('placeholder\n', encoding='utf-8')
        actual = git_candidates(self.root, self.root / '.maintenance/audit')
        self.assertEqual(actual, sorted(('.gitignore', 'modules/example.py', 'scripts/setup_env.ps1',
            'test/test_github_release.py', 'configs/dataset.yaml', *DIRECTORY_MARKERS)))

    def test_missing_files_and_forced_model_candidate_are_rejected(self):
        names = self.fixture()
        with self.assertRaisesRegex(ValueError, '缺少必要入口'):
            audit_files(self.root, names[1:])
        with self.assertRaisesRegex(ValueError, 'outside_public_allowlist'):
            audit_files(self.root, names + ['modules/model.onnx'])

    def test_directory_markers_must_remain_empty(self):
        """目录骨架可以发布，改名混入占位文件的内容必须拒绝。"""
        names = self.fixture()
        for name in DIRECTORY_MARKERS:
            target = self.root / name
            with self.subTest(name=name):
                target.write_text('private payload', encoding='utf-8')
                with self.assertRaisesRegex(ValueError, 'nonempty_directory_marker'):
                    audit_files(self.root, names)
                target.write_bytes(b'')
        self.assertEqual(audit_files(self.root, names)['file_count'], len(names))

    def test_credentials_are_rejected_without_echoing_the_value(self):
        names = self.fixture()
        secret = 'sk-' + 'a9B7' * 10
        (self.root / 'README.md').write_text('token = ' + secret, encoding='utf-8')
        with self.assertRaises(ValueError) as captured:
            audit_files(self.root, names)
        self.assertIn('api_token', str(captured.exception))
        self.assertNotIn(secret, str(captured.exception))

    def test_invalid_utf8_and_binary_renamed_as_python_are_rejected(self):
        names = self.fixture()
        target = self.root / 'scripts/example.py'
        for value in (b'\x80\xff\xfe', b'PK\x00\x00binary'):
            target.write_bytes(value)
            with self.assertRaisesRegex(ValueError, 'invalid_utf8_or_python'):
                audit_files(self.root, names + ['scripts/example.py'])

    def test_delayed_and_package_imports_must_exist_in_exported_set(self):
        """本机存在但未打包的夹具不算闭包完整，延迟导入也必须检查。"""
        names = self.fixture()
        private_module = self.root / 'test/test_private_fixture.py'
        private_module.write_text('value = 1\n', encoding='utf-8')
        caller = self.root / 'scripts/example.py'
        for statement in ('from test.test_private_fixture import value',
                          'from test import test_private_fixture'):
            caller.write_text('def delayed():\n    ' + statement + '\n', encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'missing_public_import'):
                audit_files(self.root, names + ['scripts/example.py'])

    def test_only_private_new_destinations_are_allowed(self):
        for name in ('../outside', 'artifacts/release', '.maintenance',
                     'configs/release', '/tmp/release'):
            with self.subTest(name=name), self.assertRaises(ValueError):
                private_destination(self.root, name)
        self.assertEqual(private_destination(self.root, '.maintenance/release/source'),
                         self.root / '.maintenance/release/source')

    def test_snapshot_and_zip_have_exact_inventory_and_bytes(self):
        names = self.fixture()
        inventory = audit_files(self.root, names)
        destination = self.root / '.maintenance/release/source'
        copy_snapshot(self.root, destination, inventory)
        archive = self.root / '.maintenance/release/source.zip'
        result = write_archive(destination, archive, inventory)
        self.assertEqual(result['sha256'], hashlib.sha256(archive.read_bytes()).hexdigest())
        with zipfile.ZipFile(archive) as output:
            self.assertEqual(sorted(output.namelist()), names)
        self.assertEqual(sorted(path.relative_to(destination).as_posix()
            for path in destination.rglob('*') if path.is_file()), names)
        with self.assertRaises(FileExistsError):
            copy_snapshot(self.root, destination, inventory)
        with self.assertRaises(FileExistsError):
            write_archive(destination, archive, inventory)


if __name__ == '__main__':
    unittest.main()
