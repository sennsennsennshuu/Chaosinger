"""云端归档的真实文件安全回归；夹具全部位于artifacts，不连接SSH。"""
from __future__ import annotations

import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import tarfile
import unittest
from unittest.mock import patch
from uuid import uuid4

from scripts.cloud_unpack import (verified_extract, prepare_destination, remove_obsolete_flash_state,
    protected_asset_identity, verify_uploaded_archive, validate_upload_ticket, remove_uploaded_archive)


class CloudUnpackTests(unittest.TestCase):
    """使用真实软/硬链接和归档验证字节保护；不使用旧项目作为夹具。"""

    def setUp(self):
        self.root = Path('artifacts/test_cloud_unpack') / uuid4().hex
        self.root.mkdir(parents=True)
        self.addCleanup(shutil.rmtree, self.root)
        self.archive = self.root / 'source.tar.gz'
        self.target = self.root / 'independent_v3'
        self.upload = 'artifacts/sync/' + 'a' * 16 + '.' + uuid4().hex + '.tar.gz'
        self.identity = 'a' * 64

    def write(self, name, data):
        path = self.target / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        return path

    def symlink(self, link, target, *, directory=False):
        # 相对链接只指向本次artifacts夹具；权限不足时明确skip，不能改ACL或绕过策略。
        try:
            link.symlink_to(os.path.relpath(target, link.parent), target_is_directory=directory)
        except OSError as error:
            self.skipTest('本机不允许创建软链接：' + str(error))

    def hardlink(self, victim, target):
        try:
            os.link(victim, target)
        except OSError as error:
            self.skipTest('本机文件系统不支持硬链接：' + str(error))

    def package(self, members):
        with tarfile.open(self.archive, 'w:gz') as output:
            for name, data in members:
                item = tarfile.TarInfo(name)
                item.size = len(data)
                output.addfile(item, io.BytesIO(data))
        return {name: hashlib.sha256(data).hexdigest() for name, data in members}

    def flash_expected(self):
        expected = {}
        for name in ('base.yaml', 'variance.yaml', 'acoustic.yaml', 'dataset.yaml'):
            path = self.write('configs/' + name, b'schema_version: 3\n')
            expected['configs/' + name] = hashlib.sha256(path.read_bytes()).hexdigest()
        name = 'artifacts/v3_gates/local_acceptance.json'
        path = self.write(name, json.dumps({'schema_version': 3, 'passed': True,
                                            'source_identity': self.identity}).encode())
        expected[name] = hashlib.sha256(path.read_bytes()).hexdigest()
        return expected

    def test_real_files_and_unicode_roundtrip(self):
        expected = self.package([('configs/base.yaml', b'schema_version: 3\n'),
                                 ('docs/说明.md', '独立v3目录'.encode())])
        self.assertEqual(verified_extract(self.archive, self.target, expected), 2)
        self.assertEqual((self.target / 'docs/说明.md').read_text(encoding='utf-8'), '独立v3目录')

    def test_corrupt_late_member_does_not_replace_existing_source(self):
        expected = self.package([('config.py', b'new'), ('bad.py', b'bad')])
        victim = self.write('config.py', b'old')
        expected['bad.py'] = '0' * 64
        with self.assertRaisesRegex(ValueError, 'SHA256'):
            verified_extract(self.archive, self.target, expected)
        self.assertEqual(victim.read_bytes(), b'old')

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
        external = self.root / 'v2_victim'
        external.mkdir()
        self.target.mkdir()
        self.symlink(self.target / 'linked', external, directory=True)
        expected = self.package([('linked/no_write.py', b'forbidden')])
        with self.assertRaisesRegex(ValueError, '链接'):
            verified_extract(self.archive, self.target, expected)
        self.assertFalse((external / 'no_write.py').exists())

    def test_reject_tar_link(self):
        with tarfile.open(self.archive, 'w:gz') as output:
            item = tarfile.TarInfo('link.py')
            item.type, item.linkname = tarfile.SYMTYPE, '../outside.py'
            output.addfile(item)
        with self.assertRaisesRegex(ValueError, '普通文件'):
            verified_extract(self.archive, self.target, {'link.py': hashlib.sha256(b'').hexdigest()})

    def test_extract_rejects_protected_assets_and_gitkeep_even_with_valid_manifest(self):
        for name in ('data/full_label/source.wav', 'data/full_label/.gitkeep', 'checkpoints/.gitkeep',
                     'env/bin/python', 'checkpoints/vocal2midi2/llama_runtime/lib.so'):
            with self.subTest(name=name):
                victim = self.write(name, b'protected')
                before = victim.stat().st_mtime_ns
                expected = self.package([(name, b'overwrite')])
                with self.assertRaisesRegex(ValueError, '受保护'):
                    verified_extract(self.archive, self.target, expected)
                self.assertEqual(victim.read_bytes(), b'protected')
                self.assertEqual(victim.stat().st_mtime_ns, before)

    def test_upload_preparation_checks_actual_filename_before_creation(self):
        with patch('scripts.cloud_unpack._member', side_effect=ValueError('链接')):
            with self.assertRaisesRegex(ValueError, '链接'):
                prepare_destination(self.target, self.upload)
        self.assertFalse(self.target.exists())
        report = prepare_destination(self.target, self.upload)
        self.assertEqual(report['archive'], self.upload)
        self.assertEqual(report['safe_root'], self.target.resolve().as_posix())
        self.assertFalse((self.target / self.upload).exists())

    def test_upload_preparation_rejects_non_nonce_or_wrong_root_paths(self):
        for name in ('artifacts/sync/source.tar.gz', '../v2/a.tar.gz',
                     'checkpoints/' + 'a' * 16 + '.' + 'b' * 32 + '.tar.gz', '/tmp/file.tar.gz'):
            with self.subTest(name=name), self.assertRaises(ValueError):
                prepare_destination(self.target, name)
        self.assertFalse(self.target.exists())

    def test_upload_preparation_refuses_existing_regular_file_without_touching_bytes(self):
        prepare_destination(self.target, self.upload)
        path = self.target / self.upload
        path.write_bytes(b'previous-upload')
        with self.assertRaises(FileExistsError):
            prepare_destination(self.target, self.upload)
        self.assertEqual(path.read_bytes(), b'previous-upload')

    def test_upload_preparation_refuses_existing_file_and_hardlink_without_touching_bytes(self):
        reservation = prepare_destination(self.target, self.upload)
        target = self.target / reservation['archive']
        victim = self.write('checkpoints/victim.bin', b'must-stay')
        self.hardlink(victim, target)
        before = victim.stat().st_mtime_ns
        with self.assertRaises(FileExistsError):
            prepare_destination(self.target, self.upload)
        self.assertEqual(victim.read_bytes(), b'must-stay')
        self.assertEqual(victim.stat().st_mtime_ns, before)
        target.unlink()
        target.write_bytes(b'previous-upload')
        with self.assertRaises(FileExistsError):
            prepare_destination(self.target, self.upload)
        self.assertEqual(target.read_bytes(), b'previous-upload')

    def test_upload_preparation_refuses_symlink_and_dangling_symlink(self):
        prepare_destination(self.target, self.upload)
        target = self.target / self.upload
        victim = self.write('checkpoints/victim.bin', b'must-stay')
        self.symlink(target, victim)
        with self.assertRaisesRegex(ValueError, '链接'):
            prepare_destination(self.target, self.upload)
        self.assertEqual(victim.read_bytes(), b'must-stay')
        target.unlink()
        self.symlink(target, self.target / 'missing')
        with self.assertRaisesRegex(ValueError, '链接'):
            prepare_destination(self.target, self.upload)
        self.assertFalse((self.target / 'missing').exists())

    def test_upload_preparation_refuses_linked_project_root(self):
        victim = self.root / 'v2_victim'
        victim.mkdir()
        self.symlink(self.target, victim, directory=True)
        with self.assertRaisesRegex(ValueError, '链接'):
            prepare_destination(self.target, self.upload)
        self.assertFalse((victim / 'artifacts').exists())

    def uploaded(self):
        reservation = prepare_destination(self.target, self.upload)
        path = self.target / self.upload
        path.write_bytes(b'archive-payload')
        ticket = verify_uploaded_archive(self.target, reservation,
            hashlib.sha256(path.read_bytes()).hexdigest(), path.stat().st_size)
        return path, ticket

    def test_archive_ticket_hash_and_cleanup_only_own_upload(self):
        path, ticket = self.uploaded()
        other = self.write('artifacts/sync/another-session.tar.gz', b'other-session')
        self.assertEqual(validate_upload_ticket(self.target, ticket), path.absolute())
        result = remove_uploaded_archive(self.target, ticket)
        self.assertTrue(result['removed'])
        self.assertFalse(path.exists())
        self.assertEqual(other.read_bytes(), b'other-session')

    def test_archive_sha_or_size_mismatch_refuses_ticket_and_keeps_upload(self):
        path, ticket = self.uploaded()
        for digest, size in (('0' * 64, ticket['bytes']), (ticket['sha256'], ticket['bytes'] + 1)):
            with self.subTest(digest=digest, size=size), self.assertRaisesRegex(ValueError, 'SHA256'):
                verify_uploaded_archive(self.target, ticket['reservation'], digest, size)
        self.assertEqual(path.read_bytes(), b'archive-payload')

    def test_upload_ticket_rejects_replacement_file_and_keeps_new_bytes(self):
        path, ticket = self.uploaded()
        replacement = self.write('artifacts/sync/replacement', b'different-content')
        os.replace(replacement, path)
        with self.assertRaises(ValueError):
            remove_uploaded_archive(self.target, ticket)
        self.assertEqual(path.read_bytes(), b'different-content')

    def test_upload_verification_refuses_hardlink_and_unchanged_victim(self):
        reservation = prepare_destination(self.target, self.upload)
        victim = self.write('env/victim', b'protected-bytes')
        self.hardlink(victim, self.target / self.upload)
        with self.assertRaisesRegex(ValueError, '硬链接'):
            verify_uploaded_archive(self.target, reservation, hashlib.sha256(b'protected-bytes').hexdigest(), 15)
        self.assertEqual(victim.read_bytes(), b'protected-bytes')

    def test_upload_ticket_rejects_nonce_or_root_identity_changes(self):
        path, ticket = self.uploaded()
        for key, value in (('nonce', 'b' * 32), ('safe_root', '/another/root'), ('root_identity', {})):
            changed = json.loads(json.dumps(ticket))
            changed['reservation'][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                remove_uploaded_archive(self.target, changed)
        self.assertTrue(path.exists())

    def test_upload_cleanup_permission_failure_leaves_archive_and_never_retries(self):
        path, ticket = self.uploaded()
        with patch.object(Path, 'unlink', side_effect=PermissionError('policy denied')) as unlink:
            with self.assertRaisesRegex(RuntimeError, '保留现场且不重试'):
                remove_uploaded_archive(self.target, ticket)
        self.assertEqual(unlink.call_count, 1)
        self.assertEqual(path.read_bytes(), b'archive-payload')

    def test_flash_cleanup_only_proven_obsolete_receipts(self):
        expected = self.flash_expected()
        old = {'configs/cloud.yaml': b'old config',
               'artifacts/v3_gates/model_768_cuda_gate.json': b'{"width":768}',
               'artifacts/v3_gates/source_replay_variance.json': json.dumps({'source_identity': 'b' * 64}).encode()}
        protected = {
            'artifacts/v3_gates/model_384_cuda_gate.json': b'{"width":384}',
            'artifacts/v3_gates/coupled_384_cuda.json': b'{"hidden_size":384}',
            'artifacts/v3_gates/v2_readonly_baseline.json': b'{"width":768}',
            'artifacts/v3_gates/flash_readonly_baseline.json': b'{"source_identity":"old"}',
            'artifacts/v3_gates/onnx_production_384d/variance/manifest.json': b'{"hidden_size":384}',
            'artifacts/v3_gates/onnx_production_384d/variance/cuda.log': b'384d current log',
            'artifacts/v3_gates/old/unit.log': b'old log has no verifiable identity',
            'artifacts/v3_gates/old/arbitrary.json': b'{"width":768}',
            'artifacts/v3_gates/model_parameter_counts.json': b'{"width":384}',
            'artifacts/v3_gates/onnx_production.json': b'{"models":{"variance":{"parameter_count":124830029}}}',
            'artifacts/v3_gates/source_replay_acoustic.json': b'{"math_sources":{}}',
            'data/full_label/.gitkeep': b'', 'checkpoints/.gitkeep': b'',
            'data/full_label/source.wav': b'audio', 'checkpoints/model.pt': b'weights',
            'env/bin/python': b'python', 'checkpoints/vocal2midi2/llama_runtime/libllama.so': b'library',
        }
        for name, data in {**old, **protected}.items():
            self.write(name, data)
        before = {name: (data, (self.target / name).stat().st_mtime_ns) for name, data in protected.items()}
        result = remove_obsolete_flash_state(self.target, expected)
        self.assertEqual({item['path'] for item in result['removed']}, set(old))
        for name, (data, mtime) in before.items():
            self.assertEqual((self.target / name).read_bytes(), data, name)
            self.assertEqual((self.target / name).stat().st_mtime_ns, mtime, name)

    def test_cleanup_preserves_current_identity_384_counts_and_ambiguous_contents(self):
        expected = self.flash_expected()
        rows = {'model_768_cuda_gate.json': {'source_identity': self.identity, 'width': 768},
                'source_replay_variance.json': {'source_identity': 'b' * 64, 'model_config': {'hidden_size': 384}},
                'source_replay_acoustic.json': {'source_identity': 'b' * 64, 'parameters': 129101464},
                'unit_summary.json': {'source_identity': 'not-a-sha'}, 'onnx_production.json': []}
        for name, value in rows.items():
            self.write('artifacts/v3_gates/' + name, json.dumps(value).encode())
        self.assertEqual(remove_obsolete_flash_state(self.target, expected)['removed'], [])
        for name in rows:
            self.assertTrue((self.target / 'artifacts/v3_gates' / name).exists())

    def test_cleanup_refuses_changed_new_source_before_deleting(self):
        expected = self.flash_expected()
        old = self.write('configs/cloud.yaml', b'old')
        with self.assertRaises(ValueError):
            remove_obsolete_flash_state(self.target, {})
        (self.target / 'configs/base.yaml').write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError, '验签'):
            remove_obsolete_flash_state(self.target, expected)
        self.assertEqual(old.read_bytes(), b'old')

    def test_cleanup_refuses_invalid_acceptance_or_extra_config_before_deleting(self):
        expected = self.flash_expected()
        old = self.write('configs/cloud.yaml', b'old')
        self.write('configs/local.yaml', b'unexpected')
        with self.assertRaisesRegex(ValueError, '非正式'):
            remove_obsolete_flash_state(self.target, expected)
        self.assertEqual(old.read_bytes(), b'old')
        (self.target / 'configs/local.yaml').unlink()
        path = self.write('artifacts/v3_gates/local_acceptance.json', b'{"passed":false}')
        expected['artifacts/v3_gates/local_acceptance.json'] = hashlib.sha256(path.read_bytes()).hexdigest()
        with self.assertRaisesRegex(ValueError, 'source_identity'):
            remove_obsolete_flash_state(self.target, expected)
        self.assertEqual(old.read_bytes(), b'old')

    def test_cleanup_whitelisted_hardlink_is_rejected_and_victim_unchanged(self):
        expected = self.flash_expected()
        old = self.write('configs/cloud.yaml', b'old config')
        victim = self.write('data/full_label/victim.wav', b'{"width":768}')
        self.hardlink(victim, self.target / 'artifacts/v3_gates/model_768_cuda_gate.json')
        with self.assertRaisesRegex(ValueError, '硬链接'):
            remove_obsolete_flash_state(self.target, expected)
        self.assertEqual(victim.read_bytes(), b'{"width":768}')
        self.assertEqual(old.read_bytes(), b'old config')

    def test_protected_identity_is_metadata_only_and_detects_changes(self):
        for name in ('data/full_label/a.wav', 'checkpoints/a.pt', 'env/a.py',
                     'checkpoints/vocal2midi2/llama_runtime/a.so'):
            self.write(name, b'original')
        with patch.object(Path, 'open', side_effect=AssertionError('不能回读受保护文件内容')):
            before = protected_asset_identity(self.target)
            self.assertEqual(before, protected_asset_identity(self.target))
        (self.target / 'checkpoints/a.pt').write_bytes(b'changed')
        after = protected_asset_identity(self.target)
        self.assertNotEqual(before['checkpoints'], after['checkpoints'])
        self.assertEqual(before['data/full_label'], after['data/full_label'])
        # 运行时由checkpoints整体保护；运行库改动也必须进入同一元数据指纹。
        (self.target / 'checkpoints/vocal2midi2/llama_runtime/a.so').write_bytes(b'changed-runtime')
        runtime_after = protected_asset_identity(self.target)
        self.assertNotEqual(after['checkpoints'], runtime_after['checkpoints'])
        for name in ('data/full_label', 'env'):
            self.assertEqual(after[name], runtime_after[name])

    def test_protected_identity_does_not_follow_env_interpreter_symlink(self):
        for name in ('data/full_label/a.wav', 'checkpoints/a.pt', 'env/a.py',
                     'checkpoints/vocal2midi2/llama_runtime/a.so'):
            self.write(name, b'original')
        outside = self.root / 'system-python'
        outside.write_bytes(b'python-one')
        self.symlink(self.target / 'env/python', outside)
        before = protected_asset_identity(self.target)
        outside.write_bytes(b'python-two-expanded')
        self.assertEqual(before, protected_asset_identity(self.target))


if __name__ == '__main__':
    unittest.main(verbosity=2)
