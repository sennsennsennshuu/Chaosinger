"""VR 缺失资产补齐边界；只使用 test/ 内真实本地临时文件，不连接云端。

票据由真实 prepare_destination / verify_uploaded_archive 签发，拒绝路径不模拟
成功发布。os.link／symlink 能力不足时明确 skip；不改 ACL、不改文件系统、
不以 copy、replace 或 mock 成功来绕过 H 盘缺少硬链接的事实。
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from uuid import uuid4

from scripts import cloud_unpack as unpack

CONFIG = 'checkpoints/vr/config.yaml'
MODEL = 'checkpoints/vr/model.pt'


def sha(payload):
    return hashlib.sha256(payload).hexdigest()


class VRAssetsCase(unittest.TestCase):
    """每例独立且自动清理；测试根保留为项目内相对路径，禁止操作正式 checkpoints。"""

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix='test_v3_cloud_vr_assets_', dir='test')
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(os.path.relpath(self.temporary.name, Path.cwd()))
        if not self.root.resolve().is_relative_to(Path('test').resolve()):
            raise RuntimeError('测试临时目录必须严格位于当前项目 test/ 内')
        self.target = self.root / 'independent_v3'
        self.target.mkdir()
        self.payloads = {CONFIG: b'sr: 44100\nn_fft: 2048\nhop_length: 512\n',
                         MODEL: b'vr-unit-fixture-weights\x00\x01'}
        self.expected = {name: sha(data) for name, data in self.payloads.items()}

    def write(self, name, payload):
        path = self.target / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)
        return path

    def snapshot(self, path):
        """字节和关键文件身份同时比较，不能用同内容覆盖后声称未改动。"""
        info = path.stat()
        return (path.read_bytes(), info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_nlink)

    def upload(self, name=MODEL, *, payload=None):
        data = self.payloads[name] if payload is None else payload
        archive = 'artifacts/sync/' + 'a' * 16 + '.' + uuid4().hex + '.tar.gz'
        reservation = unpack.prepare_destination(self.target, archive)
        path = self.target / archive
        path.write_bytes(data)
        ticket = unpack.verify_uploaded_archive(self.target, reservation, sha(data), len(data))
        return path, ticket

    def assert_no_vr_files(self):
        for name in self.expected:
            self.assertFalse(os.path.lexists(self.target / name), name)

    def assert_no_staging(self):
        self.assertEqual(list(self.target.glob('checkpoints/vr/.vr-*.tmp')), [])

    def require_hardlinks(self):
        """真实探测本例所在文件系统，不创建其它盘夹具或模拟成功。"""
        source = self.write('capabilities/source', b'hardlink-probe')
        target = source.with_name('alias')
        try:
            os.link(source, target)
        except OSError as error:
            self.skipTest('本地文件系统不支持硬链接；Linux 待实测：' + str(error))
        self.assertGreaterEqual(source.stat().st_nlink, 2)
        self.assertEqual(source.stat().st_ino, target.stat().st_ino)
        target.unlink()

    def symlink(self, link, target, *, directory=False):
        link.parent.mkdir(parents=True, exist_ok=True)
        try:
            link.symlink_to(os.path.relpath(target, link.parent), target_is_directory=directory)
        except OSError as error:
            self.skipTest('本机不允许真实软链接：' + str(error))


class TestV3CloudVRPlan(VRAssetsCase):
    def test_missing_plan_is_sorted_complete_and_read_only(self):
        before = sorted(path.relative_to(self.target).as_posix() for path in self.target.rglob('*'))
        result = unpack.vr_upload_plan(self.target, self.expected)
        self.assertEqual(result, {'missing': sorted(self.expected), 'existing_verified': []})
        self.assertEqual(sorted(path.relative_to(self.target).as_posix() for path in self.target.rglob('*')), before)

    def test_plan_preserves_existing_same_sha_file_identity(self):
        files = {name: self.write(name, data) for name, data in self.payloads.items()}
        before = {name: self.snapshot(path) for name, path in files.items()}
        result = unpack.vr_upload_plan(self.target, self.expected)
        self.assertEqual(result, {'missing': [], 'existing_verified': sorted(self.expected)})
        self.assertEqual(before, {name: self.snapshot(path) for name, path in files.items()})

    def test_partial_plan_only_requests_missing_counterpart(self):
        for present, missing in ((CONFIG, MODEL), (MODEL, CONFIG)):
            with self.subTest(present=present):
                path = self.write(present, self.payloads[present])
                before = self.snapshot(path)
                self.assertEqual(unpack.vr_upload_plan(self.target, self.expected),
                                 {'missing': [missing], 'existing_verified': [present]})
                self.assertEqual(self.snapshot(path), before)
                path.unlink()

    def test_any_existing_wrong_sha_blocks_plan_and_publish_before_ticket(self):
        source, ticket = self.upload()
        for name in (CONFIG, MODEL):
            with self.subTest(name=name):
                existing = self.write(name, b'keep-other-existing-vr-asset')
                before = self.snapshot(existing)
                with self.assertRaisesRegex(ValueError, '不一致'):
                    unpack.vr_upload_plan(self.target, self.expected)
                with patch.object(unpack, 'validate_upload_ticket') as validate:
                    with self.assertRaisesRegex(ValueError, '不一致'):
                        unpack.publish_missing_vr(self.target, ticket, MODEL, self.expected)
                validate.assert_not_called()
                self.assertEqual(self.snapshot(existing), before)
                self.assertTrue(source.exists())
                existing.unlink()
        self.assert_no_staging()

    def test_invalid_or_additional_manifest_names_are_rejected(self):
        for expected in ({}, {MODEL: self.expected[MODEL]},
                {**self.expected, 'checkpoints/vr/other.pt': 'a' * 64},
                {MODEL: self.expected[MODEL], '../v2/model.pt': self.expected[CONFIG]},
                dict(self.expected.items()).items(), None):
            with self.subTest(expected=expected), self.assertRaises(ValueError):
                unpack.vr_upload_plan(self.target, expected)
        self.assert_no_vr_files()

    def test_digest_format_is_strict_and_never_creates_targets(self):
        for digest in ('A' * 64, 'a' * 63, 'g' * 64, '', 0, None, True):
            with self.subTest(digest=digest), self.assertRaises(ValueError):
                unpack.vr_upload_plan(self.target, {**self.expected, MODEL: digest})
        self.assert_no_vr_files()

    def test_existing_directory_at_each_file_path_is_rejected(self):
        for name in (CONFIG, MODEL):
            path = self.target / name
            path.mkdir(parents=True)
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, '普通文件'):
                unpack.vr_upload_plan(self.target, self.expected)
            self.assertTrue(path.is_dir())
            path.rmdir()

    def test_unrelated_protected_files_remain_byte_identical(self):
        paths = [self.write(name, ('original:' + name).encode('utf-8')) for name in
                 ('checkpoints/unrelated.pt', 'checkpoints/vr/owner.note',
                  'data/full_label/original.wav', 'env/owner', 'checkpoints/vocal2midi2/llama_runtime/owner')]
        before = [self.snapshot(path) for path in paths]
        unpack.vr_upload_plan(self.target, self.expected)
        self.assertEqual([self.snapshot(path) for path in paths], before)


class TestV3CloudVRTickets(VRAssetsCase):
    def test_ticket_sha_must_match_selected_target(self):
        source, ticket = self.upload(CONFIG)
        before = self.snapshot(source)
        with self.assertRaisesRegex(ValueError, '票据.*SHA'):
            unpack.publish_missing_vr(self.target, ticket, MODEL, self.expected)
        self.assert_no_vr_files()
        self.assert_no_staging()
        self.assertEqual(self.snapshot(source), before)

    def test_missing_or_tampered_ticket_never_creates_vr(self):
        source, ticket = self.upload()
        changes = []
        for key, value in (('verified', False), ('sha256', '0' * 64),
                ('bytes', ticket['bytes'] + 1), ('file_identity', {}), ('unknown', True)):
            changes.append({**deepcopy(ticket), key: value})
        changes.extend((None, {}, {'verified': True}))
        for changed in changes:
            with self.subTest(ticket=changed), self.assertRaises(ValueError):
                unpack.publish_missing_vr(self.target, changed, MODEL, self.expected)
            self.assert_no_vr_files()
            self.assert_no_staging()
        self.assertEqual(source.read_bytes(), self.payloads[MODEL])

    def test_ticket_reservation_nonce_root_and_directory_identity_must_match(self):
        source, ticket = self.upload()
        before = self.snapshot(source)
        for key, value in (('nonce', 'b' * 32), ('safe_root', '/wrong-project'),
                ('root_identity', {}), ('parent_identity', {}), ('prepared', False)):
            changed = deepcopy(ticket)
            changed['reservation'][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                unpack.publish_missing_vr(self.target, changed, MODEL, self.expected)
        self.assert_no_vr_files()
        self.assertEqual(self.snapshot(source), before)

    def test_ticket_cannot_be_replayed_into_different_root(self):
        source, ticket = self.upload()
        other = self.root / 'other_project'
        other.mkdir()
        with self.assertRaises(ValueError):
            unpack.publish_missing_vr(other, ticket, MODEL, self.expected)
        self.assertEqual(list(other.iterdir()), [])
        self.assertTrue(source.exists())

    def test_modified_upload_bytes_are_rejected_and_preserved_for_diagnosis(self):
        source, ticket = self.upload()
        source.write_bytes(b'corrupted-upload')
        before = self.snapshot(source)
        with self.assertRaises(ValueError):
            unpack.publish_missing_vr(self.target, ticket, MODEL, self.expected)
        self.assert_no_vr_files()
        self.assert_no_staging()
        self.assertEqual(self.snapshot(source), before)

    def test_same_content_replacement_upload_cannot_reuse_original_ticket(self):
        source, ticket = self.upload()
        replacement = source.with_name('replacement')
        replacement.write_bytes(source.read_bytes())
        os.replace(replacement, source)
        before = self.snapshot(source)
        with self.assertRaisesRegex(ValueError, '身份'):
            unpack.publish_missing_vr(self.target, ticket, MODEL, self.expected)
        self.assertEqual(self.snapshot(source), before)
        self.assert_no_vr_files()

    def test_name_whitelist_is_checked_before_any_publish(self):
        source, ticket = self.upload()
        for name in ('../v2/model.pt', 'checkpoints/vr/other.pt', '/tmp/model.pt', 'checkpoints\\vr\\model.pt'):
            with self.subTest(name=name), self.assertRaises(ValueError):
                unpack.publish_missing_vr(self.target, ticket, name, self.expected)
        self.assert_no_vr_files()
        self.assertTrue(source.exists())

    def test_same_sha_existing_target_still_requires_valid_ticket(self):
        existing = self.write(MODEL, self.payloads[MODEL])
        before = self.snapshot(existing)
        with self.assertRaises(ValueError):
            unpack.publish_missing_vr(self.target, {}, MODEL, self.expected)
        self.assertEqual(self.snapshot(existing), before)
        self.assert_no_staging()


class TestV3CloudVRPublish(VRAssetsCase):
    def test_missing_pair_publishes_exact_bytes_and_keeps_uploads(self):
        self.require_hardlinks()
        for name in sorted(self.expected):
            source, ticket = self.upload(name)
            source_before = self.snapshot(source)
            result = unpack.publish_missing_vr(self.target, ticket, name, self.expected)
            self.assertEqual(result, {'path': name, 'uploaded': True, 'sha256': self.expected[name]})
            target = self.target / name
            self.assertEqual(target.read_bytes(), self.payloads[name])
            self.assertEqual(target.stat().st_nlink, 1)
            self.assertEqual(self.snapshot(source), source_before)
            self.assert_no_staging()
        self.assertEqual(unpack.vr_upload_plan(self.target, self.expected),
                         {'missing': [], 'existing_verified': sorted(self.expected)})

    def test_same_sha_existing_file_is_noop_without_even_opening_link(self):
        target = self.write(MODEL, self.payloads[MODEL])
        source, ticket = self.upload()
        before, source_before = self.snapshot(target), self.snapshot(source)
        with patch.object(unpack.os, 'link', side_effect=AssertionError('已有同SHA文件禁止重写')):
            result = unpack.publish_missing_vr(self.target, ticket, MODEL, self.expected)
        self.assertEqual(result, {'path': MODEL, 'uploaded': False, 'sha256': self.expected[MODEL]})
        self.assertEqual(self.snapshot(target), before)
        self.assertEqual(self.snapshot(source), source_before)
        self.assert_no_staging()

    def test_target_collision_between_plan_and_link_never_overwrites(self):
        self.require_hardlinks()
        source, ticket = self.upload()
        real_link = os.link
        collision = b'created-by-another-session'
        snapshots = []

        def insert_collision(temporary, target):
            # 真正调用操作系统独占 link，让碰撞由文件系统拒绝，不用 mock 模拟成功。
            Path(target).write_bytes(collision)
            snapshots.append(self.snapshot(Path(target)))
            return real_link(temporary, target)

        with patch.object(unpack.os, 'link', side_effect=insert_collision):
            with self.assertRaises(FileExistsError):
                unpack.publish_missing_vr(self.target, ticket, MODEL, self.expected)
        self.assertEqual(self.snapshot(self.target / MODEL), snapshots[0])
        self.assertEqual(source.read_bytes(), self.payloads[MODEL])
        self.assert_no_staging()

    def test_preexisting_staging_collision_is_not_deleted_or_modified(self):
        source, ticket = self.upload()
        token = 'c' * 32
        collision = self.write('checkpoints/vr/.vr-' + token + '.tmp', b'other-session-staging')
        before = self.snapshot(collision)
        with patch.object(unpack, 'uuid4', return_value=SimpleNamespace(hex=token)):
            with self.assertRaises(FileExistsError):
                unpack.publish_missing_vr(self.target, ticket, MODEL, self.expected)
        self.assertTrue(collision.exists(), '独占创建失败不能删除别的会话暂存文件')
        self.assertEqual(self.snapshot(collision), before)
        self.assert_no_vr_files()
        self.assertEqual(source.read_bytes(), self.payloads[MODEL])

    def test_real_unsupported_link_failure_has_no_copy_fallback_or_residue(self):
        source, ticket = self.upload()
        # 此用例只在当前文件系统确实拒绝 link 时验失败路径；能成功时交给成功门禁。
        probe = self.write('capabilities/source', b'probe')
        alias = probe.with_name('alias')
        try:
            os.link(probe, alias)
        except OSError:
            pass
        else:
            alias.unlink()
            self.skipTest('本文件系统支持硬链接；由真实发布成功／碰撞用例覆盖')
        with self.assertRaises(OSError):
            unpack.publish_missing_vr(self.target, ticket, MODEL, self.expected)
        self.assert_no_vr_files()
        self.assert_no_staging()
        self.assertEqual(source.read_bytes(), self.payloads[MODEL])

    def test_copy_failure_cleans_only_own_staging_and_keeps_upload(self):
        import shutil
        source, ticket = self.upload()
        with patch.object(shutil, 'copyfileobj', side_effect=OSError('injected-copy-failure')):
            with self.assertRaisesRegex(OSError, 'injected-copy-failure'):
                unpack.publish_missing_vr(self.target, ticket, MODEL, self.expected)
        self.assert_no_vr_files()
        self.assert_no_staging()
        self.assertEqual(source.read_bytes(), self.payloads[MODEL])


class TestV3CloudVRLinks(VRAssetsCase):
    def test_existing_file_symlink_and_dangling_symlink_are_rejected(self):
        victim = self.write('checkpoints/other.pt', self.payloads[MODEL])
        link = self.target / MODEL
        before = self.snapshot(victim)
        self.symlink(link, victim)
        with self.assertRaisesRegex(ValueError, '链接'):
            unpack.vr_upload_plan(self.target, self.expected)
        self.assertEqual(self.snapshot(victim), before)
        link.unlink()
        missing = self.root / 'must-not-be-created'
        self.symlink(link, missing)
        with self.assertRaisesRegex(ValueError, '链接'):
            unpack.vr_upload_plan(self.target, self.expected)
        self.assertFalse(missing.exists())

    def test_linked_vr_directory_cannot_redirect_plan_or_publish(self):
        source, ticket = self.upload()
        external = self.root / 'external-vr'
        external.mkdir()
        self.symlink(self.target / 'checkpoints/vr', external, directory=True)
        with self.assertRaisesRegex(ValueError, '链接'):
            unpack.vr_upload_plan(self.target, self.expected)
        with self.assertRaisesRegex(ValueError, '链接'):
            unpack.publish_missing_vr(self.target, ticket, MODEL, self.expected)
        self.assertEqual(list(external.iterdir()), [])
        self.assertEqual(source.read_bytes(), self.payloads[MODEL])

    def test_existing_vr_hardlink_is_rejected_without_touching_victim(self):
        self.require_hardlinks()
        victim = self.write('checkpoints/other.pt', self.payloads[MODEL])
        target = self.target / MODEL
        target.parent.mkdir(parents=True)
        os.link(victim, target)
        before = self.snapshot(victim)
        with self.assertRaisesRegex(ValueError, '硬链接'):
            unpack.vr_upload_plan(self.target, self.expected)
        self.assertEqual(self.snapshot(victim), before)
        self.assertTrue(target.exists())

    def test_uploaded_symlink_after_ticket_is_rejected_without_touching_victim(self):
        source, ticket = self.upload()
        victim = self.write('checkpoints/other.pt', self.payloads[MODEL])
        source.unlink()
        self.symlink(source, victim)
        before = self.snapshot(victim)
        with self.assertRaisesRegex(ValueError, '链接'):
            unpack.publish_missing_vr(self.target, ticket, MODEL, self.expected)
        self.assertEqual(self.snapshot(victim), before)
        self.assert_no_vr_files()

    def test_uploaded_hardlink_after_ticket_is_rejected_without_touching_victim(self):
        self.require_hardlinks()
        source, ticket = self.upload()
        alias = source.with_name('other-session-hardlink')
        os.link(source, alias)
        before = self.snapshot(source)
        with self.assertRaisesRegex(ValueError, '硬链接'):
            unpack.publish_missing_vr(self.target, ticket, MODEL, self.expected)
        self.assertEqual(self.snapshot(source), before)
        self.assertEqual(alias.read_bytes(), self.payloads[MODEL])
        self.assert_no_vr_files()


if __name__ == '__main__':
    unittest.main(verbosity=2)
