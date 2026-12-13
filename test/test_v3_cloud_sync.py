"""真实本地文件配合fakeSFTP验证上传边界；禁止真实网络连接。"""
from __future__ import annotations

from contextlib import ExitStack
import errno
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import shlex
import shutil
import stat
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
from uuid import uuid4

import paramiko
from scripts import cloud_unpack, sync_cloud as sync


class FileSFTP:
    """受害者保存在真实文件中；仅远端路径与链接语义由SFTP替身映射。"""
    def __init__(self, root):
        self.root = root
        self.aliases = {}
        self.redirect = {}
        self.modes = []
        self.before_open = None

    def local(self, remote):
        if remote in self.aliases:
            return self.aliases[remote][1]
        return self.root / PurePosixPath(remote).relative_to(sync.REMOTE_ROOT)

    def normalize(self, remote):
        return self.redirect.get(remote, remote)

    def lstat(self, remote):
        if remote in self.aliases:
            kind, victim = self.aliases[remote]
            info = victim.stat()
            return SimpleNamespace(st_mode=stat.S_IFLNK if kind == 'symlink' else info.st_mode,
                                   st_size=info.st_size)
        if remote in ('/', '/root', '/root/autodl-tmp'):
            return SimpleNamespace(st_mode=stat.S_IFDIR, st_size=0)
        return self.local(remote).lstat()

    def open(self, remote, mode):
        self.modes.append(mode)
        if mode != 'wx':
            raise AssertionError('必须使用wx独占创建，不能使用截断模式')
        if self.before_open:
            self.before_open(remote)
        # 本地xb是真实O_EXCL；即便检查后插入同名链接别名，也不能截断受害者。
        return self.local(remote).open('xb')

    def put(self, *args, **kwargs):
        raise AssertionError('禁止使用put截断上传')

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return None


class CloudSyncTests(unittest.TestCase):
    def setUp(self):
        self.root = Path('artifacts/test_cloud_sync') / uuid4().hex
        self.root.mkdir(parents=True)
        self.addCleanup(shutil.rmtree, self.root)
        self.remote = self.root / 'remote'
        (self.remote / 'artifacts/sync').mkdir(parents=True)
        self.package = self.root / 'source.tar.gz'
        self.package.write_bytes(b'real-archive-payload')
        self.victim = self.root / 'v2_victim.bin'
        self.victim.write_bytes(b'protected-victim-bytes')
        self.sftp = FileSFTP(self.remote)
        self.relative = 'artifacts/sync/' + 'a' * 16 + '.' + 'b' * 32 + '.tar.gz'
        self.reservation = {'prepared': True, 'safe_root': sync.REMOTE_ROOT, 'archive': self.relative,
                            'nonce': 'b' * 32, 'root_identity': {}, 'parent_identity': {}}
        self.destination = sync.REMOTE_ROOT + '/' + self.relative
        self.args = SimpleNamespace(include_models=False, include_auto_label_models=False,
            host_fingerprint=None, host='fake-only', port=1, user='root')

    def test_user_confirmed_flash_root_is_shared_by_upload_and_unpack(self):
        # 固定用户确认的现有目录，防止只改上传器而解包器仍写回旧目录。
        self.assertEqual(sync.REMOTE_ROOT, '/root/autodl-tmp/Chaosinger-v3-flash')
        self.assertEqual(cloud_unpack.REMOTE_ROOT, sync.REMOTE_ROOT)
        self.assertEqual(cloud_unpack.PROTECTED_PATHS, (
            'data/full_label', 'checkpoints', 'env'))

    def test_real_exclusive_upload_has_exact_bytes_and_mode(self):
        result = sync.upload_exclusive(self.sftp, self.package, self.reservation)
        self.assertEqual(self.sftp.modes, ['wx'])
        self.assertEqual(self.sftp.local(self.destination).read_bytes(), self.package.read_bytes())
        self.assertTrue(result['exclusive'])

    def test_existing_regular_file_is_unchanged_and_never_opened(self):
        path = self.sftp.local(self.destination)
        path.write_bytes(b'previous-session')
        with self.assertRaises(FileExistsError):
            sync.upload_exclusive(self.sftp, self.package, self.reservation)
        self.assertEqual(path.read_bytes(), b'previous-session')
        self.assertEqual(self.sftp.modes, [])

    def test_existing_symlink_and_hardlink_aliases_leave_real_victim_unchanged(self):
        for kind in ('symlink', 'hardlink'):
            with self.subTest(kind=kind):
                self.sftp.aliases[self.destination] = (kind, self.victim)
                before = self.victim.stat().st_mtime_ns
                with self.assertRaises(FileExistsError):
                    sync.upload_exclusive(self.sftp, self.package, self.reservation)
                self.assertEqual(self.victim.read_bytes(), b'protected-victim-bytes')
                self.assertEqual(self.victim.stat().st_mtime_ns, before)
                self.assertEqual(self.sftp.modes, [])

    def test_racing_symlink_and_hardlink_insertions_are_stopped_by_exclusive_open(self):
        for kind in ('symlink', 'hardlink'):
            with self.subTest(kind=kind):
                self.sftp.aliases.clear()
                self.sftp.before_open = lambda remote, kind=kind: self.sftp.aliases.update({remote: (kind, self.victim)})
                with self.assertRaises(FileExistsError):
                    sync.upload_exclusive(self.sftp, self.package, self.reservation)
                self.assertEqual(self.victim.read_bytes(), b'protected-victim-bytes')
        self.assertEqual(self.sftp.modes, ['wx', 'wx'])

    def test_wrong_root_nonce_and_sftp_redirect_are_rejected_before_open(self):
        for key, value in (('safe_root', '/root/autodl-tmp/Chaosinger-v2'), ('nonce', 'c' * 32)):
            with self.subTest(key=key), self.assertRaises(ValueError):
                sync.upload_exclusive(self.sftp, self.package, {**self.reservation, key: value})
        self.sftp.redirect[sync.REMOTE_ROOT] = '/root/autodl-tmp/Chaosinger-v2'
        with self.assertRaises(ValueError):
            sync.upload_exclusive(self.sftp, self.package, self.reservation)
        self.assertEqual(self.sftp.modes, [])

    def test_linked_parent_rejected_before_touching_victim(self):
        parent = str(PurePosixPath(self.destination).parent)
        self.sftp.aliases[parent] = ('symlink', self.victim)
        with self.assertRaises(ValueError):
            sync.upload_exclusive(self.sftp, self.package, self.reservation)
        self.assertEqual(self.victim.read_bytes(), b'protected-victim-bytes')
        self.assertEqual(self.sftp.modes, [])

    def test_permission_error_is_not_treated_as_missing_path(self):
        original = self.sftp.lstat
        def denied(remote):
            if remote == self.destination:
                raise PermissionError(errno.EACCES, 'denied')
            return original(remote)
        with patch.object(self.sftp, 'lstat', side_effect=denied), self.assertRaises(PermissionError):
            sync.upload_exclusive(self.sftp, self.package, self.reservation)
        self.assertEqual(self.sftp.modes, [])

    def run_sync(self, failure=None):
        """执行真实synchronize控制流，仅替换网络边界；上传仍写本地真实文件。"""
        events = []
        client = Mock()
        client.open_sftp.return_value = self.sftp
        digest = hashlib.sha256(self.package.read_bytes()).hexdigest()
        def remote_command(client, command, **kwargs):
            tokens = shlex.split(command)
            if tokens[0] == 'cd':
                events.append('remote_identity')
                identity = 'c' * 64 if failure == 'identity' else 'a' * 64
                return json.dumps({'source_identity': identity, 'acceptance_source_identity': identity})
            if '--protected-identity' in tokens:
                events.append('metadata')
                return '{}'
            if '--prepare' in tokens:
                events.append('prepare')
                self.assertEqual(tokens[tokens.index('--upload') + 1], self.relative)
                return json.dumps(self.reservation)
            if '--verify-upload' in tokens:
                events.append('verify_sha')
                self.assertEqual(self.sftp.local(self.destination).read_bytes(), self.package.read_bytes())
                if failure == 'sha':
                    raise RuntimeError('SHA mismatch')
                return json.dumps({'verified': True, 'reservation': self.reservation,
                                   'sha256': digest, 'bytes': self.package.stat().st_size, 'file_identity': {}})
            if '--archive' in tokens:
                events.append('extract')
                self.assertIn('--upload-ticket', tokens)
                return '1'
            if '--clean-obsolete-flash' in tokens:
                events.append('cleanup_old')
                return '{}'
            if '--remove-upload' in tokens:
                events.append('cleanup_own')
                if failure == 'delete':
                    raise RuntimeError('policy denied; retained ' + self.relative)
                self.sftp.local(self.destination).unlink()
                return json.dumps({'removed': True, 'archive': self.relative})
            events.append('verify_files')
            return '1'
        with ExitStack() as stack:
            stack.enter_context(patch.object(sync, 'ensure_vr_assets',return_value={'verified':True,'published':[]}))
            stack.enter_context(patch.object(sync, 'package_sources', return_value=(self.package, {'configs/base.yaml': digest})))
            stack.enter_context(patch.object(sync, 'source_identity', return_value='a' * 64))
            stack.enter_context(patch.object(sync, 'uuid4', return_value=SimpleNamespace(hex='b' * 32)))
            stack.enter_context(patch.object(paramiko, 'SSHClient', return_value=client))
            stack.enter_context(patch.object(sync, '_run', side_effect=remote_command))
            delivery = stack.enter_context(patch.object(sync, 'atomic_json'))
            try:
                result = sync.synchronize(self.args)
            except RuntimeError:
                self.assertEqual(delivery.call_count, 0)
                return events
            self.assertTrue(result['passed'])
            self.assertEqual(delivery.call_count, 1)
        return events

    def test_sync_verifies_sha_before_extract_and_cleans_only_after_full_acceptance(self):
        self.assertEqual(self.run_sync(), ['metadata', 'prepare', 'verify_sha', 'extract', 'verify_files',
                                          'cleanup_old', 'metadata', 'remote_identity', 'cleanup_own'])
        self.assertFalse(self.sftp.local(self.destination).exists())

    def test_sha_failure_stops_before_extract_and_retains_upload(self):
        self.assertEqual(self.run_sync('sha'), ['metadata', 'prepare', 'verify_sha'])
        self.assertTrue(self.sftp.local(self.destination).exists())

    def test_remote_identity_failure_does_not_delete_upload_or_issue_delivery(self):
        events = self.run_sync('identity')
        self.assertNotIn('cleanup_own', events)
        self.assertTrue(self.sftp.local(self.destination).exists())

    def test_delete_failure_has_no_retry_or_delivery_and_retains_upload(self):
        events = self.run_sync('delete')
        self.assertEqual(events.count('cleanup_own'), 1)
        self.assertTrue(self.sftp.local(self.destination).exists())

    def test_local_gate_failure_prevents_network_connection(self):
        with patch.object(sync, 'require_training_gates', side_effect=RuntimeError('not finalized')), \
                patch.object(paramiko, 'SSHClient') as client:
            with self.assertRaisesRegex(RuntimeError, 'not finalized'):
                sync.synchronize(self.args)
        client.assert_not_called()

    def test_model_copy_options_rejected_before_package_or_network(self):
        self.args.include_models = True
        with patch.object(sync, 'package_sources') as package, patch.object(paramiko, 'SSHClient') as client:
            with self.assertRaises(ValueError):
                sync.synchronize(self.args)
        package.assert_not_called()
        client.assert_not_called()

    def test_run_forwards_default_and_explicit_timeout(self):
        for timeout in (60, 900):
            client = Mock()
            output = io.BytesIO(b'ok')
            output.channel = SimpleNamespace(recv_exit_status=lambda: 0)
            client.exec_command.return_value = (None, output, io.BytesIO())
            self.assertEqual(sync._run(client, 'echo ok', timeout=timeout), 'ok')
            self.assertEqual(client.exec_command.call_args.kwargs['timeout'], timeout)


if __name__ == '__main__':
    unittest.main(verbosity=2)
