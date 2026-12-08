"""独立云端归档的真实文件落盘和目录逃逸回归；不连接SSH。"""
from __future__ import annotations

import hashlib
import io
from pathlib import Path
import tarfile
import unittest
from unittest.mock import patch
from uuid import uuid4

from scripts.cloud_unpack import verified_extract, prepare_destination


class CloudUnpackTests(unittest.TestCase):
    def setUp(self):
        self.root = Path('artifacts/test_cloud_unpack') / uuid4().hex
        self.root.mkdir(parents=True)
        self.archive = self.root / 'source.tar.gz'
        self.target = self.root / 'independent_v3'

    def package(self, members):
        with tarfile.open(self.archive, 'w:gz') as output:
            for name, data in members:
                item = tarfile.TarInfo(name)
                item.size = len(data)
                output.addfile(item, io.BytesIO(data))
        return {name: hashlib.sha256(data).hexdigest() for name, data in members}

    def test_real_files_and_unicode_roundtrip(self):
        expected = self.package([('configs/base.yaml', b'schema_version: 3\n'),
                                 ('docs/说明.md', '独立v3目录'.encode())])
        self.assertEqual(verified_extract(self.archive, self.target, expected), 2)
        self.assertEqual((self.target/'docs/说明.md').read_text(encoding='utf-8'), '独立v3目录')

    def test_corrupt_late_member_does_not_replace_existing_source(self):
        expected = self.package([('config.py', b'new'), ('bad.py', b'bad')])
        self.target.mkdir()
        (self.target/'config.py').write_bytes(b'old')
        expected['bad.py'] = '0' * 64
        with self.assertRaisesRegex(ValueError, 'SHA256'):
            verified_extract(self.archive, self.target, expected)
        self.assertEqual((self.target/'config.py').read_bytes(), b'old')

    def test_reject_duplicate_and_manifest_mismatch(self):
        for members in ([('a.py', b'a'), ('a.py', b'b')], [('a.py', b'a'), ('b.py', b'b')]):
            expected = self.package(members)
            expected.pop('b.py', None)
            with self.assertRaisesRegex(ValueError, '清单|重复'):
                verified_extract(self.archive, self.target, expected)

    def test_reject_member_path_escape(self):
        for name in ('../Chaosinger-v2/config.py', '/tmp/a.py', 'C:/a.py', 'a\\b.py', 'a/./b.py'):
            with self.subTest(name=name):
                expected = self.package([(name, b'bad')])
                with self.assertRaises(ValueError):
                    verified_extract(self.archive, self.target, expected)

    def test_existing_directory_symlink_cannot_escape(self):
        # Windows开发者模式允许本机创建链接；不更改ACL，不使用junction来绕过权限。
        external = self.root/'outside'
        external.mkdir()
        self.target.mkdir()
        try:
            (self.target/'linked').symlink_to(external.resolve(), target_is_directory=True)
        except OSError as error:
            self.skipTest('当前Windows未允许创建symlink：' + str(error))
        expected = self.package([('linked/no_write.py', b'forbidden')])
        with self.assertRaisesRegex(ValueError, '链接'):
            verified_extract(self.archive, self.target, expected)
        self.assertFalse((external/'no_write.py').exists())

    def test_reject_tar_link(self):
        with tarfile.open(self.archive, 'w:gz') as output:
            item = tarfile.TarInfo('link.py')
            item.type, item.linkname = tarfile.SYMTYPE, '../outside.py'
            output.addfile(item)
        with self.assertRaisesRegex(ValueError, '普通文件'):
            verified_extract(self.archive, self.target, {'link.py': hashlib.sha256(b'').hexdigest()})

    def test_upload_preparation_checks_before_any_creation(self):
        # 使用生产接收器要求的随机 nonce 归档名，确保失败确实来自创建前路径检查。
        nonce = uuid4().hex
        archive = 'artifacts/sync/' + 'a' * 16 + '.' + nonce + '.tar.gz'
        with patch('scripts.cloud_unpack._member', side_effect=ValueError('链接')):
            with self.assertRaisesRegex(ValueError, '链接'):
                prepare_destination(self.target, archive)
        self.assertFalse(self.target.exists())
        prepared = prepare_destination(self.target, archive)
        self.assertTrue(prepared['prepared'])
        self.assertEqual(prepared['archive'], archive)
        self.assertEqual(prepared['nonce'], nonce)
        self.assertTrue((self.target/'artifacts/sync').is_dir())
        # 准备阶段仅创建经过核验的父目录，实际上传文件仍必须由上传器独占创建。
        self.assertFalse((self.target/archive).exists())



if __name__ == '__main__':
    unittest.main()
