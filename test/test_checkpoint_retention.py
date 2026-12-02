"""ACO/VAR 共用的断点轮换：真实提交/续训、运维切换和无效策略保护。"""
from __future__ import annotations

from copy import deepcopy
import json
import os
from pathlib import Path
import tempfile
import unittest

from basics.config import PROJECT_ROOT, load_config
from utils.checkpoint import CheckpointError, CheckpointManager, validate_retention_policy


class CheckpointRetentionTests(unittest.TestCase):
    def setUp(self):
        root = Path('test/.tmp')
        root.mkdir(parents=True, exist_ok=True)
        self.temporary = tempfile.TemporaryDirectory(dir=root)
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name).resolve()
        self.manager = CheckpointManager(self.root.relative_to(PROJECT_ROOT).as_posix(),
                                         use_runtime_retention=True)

    def files(self, steps):
        paths = []
        for order, step in enumerate(steps):
            path = self.root / f'step_{step:09d}_{order:032x}.pt'
            path.write_bytes(b'prune_candidate_only')
            # Windows 的部分真实数据盘不接受 1970 年或纳秒级时间戳；
            # 用现代日期和四秒间隔，兼容其文件系统的时间范围及粒度。
            stamp = 1_700_000_000 + 4 * order
            os.utime(path, (stamp, stamp))
            paths.append(path)
        return paths

    def retained_steps(self):
        return sorted(int(path.name.split('_')[1]) for path in self.root.glob('step_*.pt'))

    def test_both_task_defaults_and_manager_share_one_policy(self):
        for file in ('configs/base.yaml', 'configs/variance.yaml', 'configs/acoustic.yaml'):
            with self.subTest(config=file):
                value = load_config(file).training
                self.assertEqual((value.keep_checkpoints, value.permanent_ckpt_start,
                                  value.permanent_ckpt_interval), (5, 10000, 10000))
        self.assertEqual(self.manager._retention_policy(), (5, 10000, 10000))

    def test_positive_10k_milestones_union_latest_five_and_preserve_unowned_files(self):
        steps = [0, 1000, 10000, 11000, 20000, 21000, 22000, 23000, 24000, 25000]
        paths = self.files(steps)
        foreign = self.root / 'selected_teacher.pt'
        foreign.write_bytes(b'explicitly_selected')
        self.assertEqual(self.manager._prune(paths[-1]), [])
        self.assertEqual(self.retained_steps(), [10000, 20000, 21000, 22000, 23000, 24000, 25000])
        self.assertEqual(foreign.read_bytes(), b'explicitly_selected')

    def test_milestone_in_latest_five_is_one_file_and_latest_is_always_retained(self):
        paths = self.files([10000, 20000, 26000, 27000, 28000, 29000, 30000])
        self.assertEqual(self.manager._prune(paths[-1]), [])
        self.assertEqual(self.retained_steps(), [10000, 20000, 26000, 27000, 28000, 29000, 30000])
        # 恢复旧步数后保存，不能用数值步号代替最近提交顺序，或误删当前 latest。
        old_latest = self.files([12000])[0]
        os.utime(old_latest, (1_600_000_000, 1_600_000_000))
        self.assertEqual(self.manager._prune(old_latest), [])
        self.assertIn(12000, self.retained_steps())

    def test_runtime_policy_is_reloaded_and_legacy_config_and_pt_bytes_stay_unchanged(self):
        legacy = CheckpointManager(self.root.relative_to(PROJECT_ROOT).as_posix(), 3, 2000, 2000,
                                   use_runtime_retention=True)
        paths = self.files([2000, 4000, 6000, 8000, 10000, 11000, 12000, 13000, 14000])
        before = {path.name: path.read_bytes() for path in paths}
        self.assertEqual(legacy._retention_policy(), (3, 2000, 2000))
        policy = legacy.set_retention(5, 10000, 10000)
        self.assertEqual(before, {path.name: path.read_bytes() for path in paths})
        self.assertEqual((legacy.keep_checkpoints, legacy.permanent_ckpt_interval), (3, 2000))
        self.assertEqual(json.loads((self.root / 'retention.json').read_text(encoding='utf-8')), policy)
        self.assertEqual(legacy._prune(paths[-1]), [])
        self.assertEqual(self.retained_steps(), [10000, 11000, 12000, 13000, 14000])
        legacy.set_retention(2, 10000, 10000)
        self.assertEqual(legacy._prune(paths[-1]), [])
        self.assertEqual(self.retained_steps(), [10000, 13000, 14000])

    def test_invalid_or_duplicate_policy_skips_deletion(self):
        paths = self.files([1000, 2000, 3000, 4000, 5000, 6000])
        for raw in ('{"schema":', '{}', '[]',
                    '{"schema":"chaosinger.checkpoint_retention.v1",'
                    '"keep_checkpoints":1,"keep_checkpoints":5,'
                    '"permanent_ckpt_start":10000,"permanent_ckpt_interval":10000}'):
            with self.subTest(policy=raw):
                (self.root / 'retention.json').write_text(raw, encoding='utf-8')
                self.assertTrue(self.manager._prune(paths[-1]))
                self.assertEqual(len(self.retained_steps()), 6)

    def test_policy_rejects_bad_types_and_unknown_keys_without_overwrite(self):
        valid = self.manager.set_retention(5, 10000, 10000)
        saved = (self.root / 'retention.json').read_bytes()
        for key, value in (('keep_checkpoints', True), ('keep_checkpoints', 0),
                           ('permanent_ckpt_start', -1), ('permanent_ckpt_interval', 1.5),
                           ('unexpected', 123)):
            with self.subTest(key=key, value=value):
                invalid = dict(valid, **{key: value})
                with self.assertRaises(CheckpointError):
                    validate_retention_policy(invalid)
                self.assertEqual((self.root / 'retention.json').read_bytes(), saved)

    def test_maintenance_transaction_can_keep_all_files_despite_runtime_policy(self):
        # 扩训/迁移事务须先完整提交新状态再发布配置，失败时还要恢复旧入口。
        # 专用 manager 的“全保留”不能被正式运行的清理策略意外覆盖。
        paths = self.files([1000, 2000, 3000, 4000, 5000, 6000])
        self.manager.set_retention(1, 10000, 10000)
        transaction = CheckpointManager(self.root.relative_to(PROJECT_ROOT).as_posix(), 100, 0, 0)
        self.assertEqual(transaction._prune(paths[-1]), [])
        self.assertEqual(self.retained_steps(), [1000, 2000, 3000, 4000, 5000, 6000])

    def test_explicit_reset_archives_runtime_policy_and_failure_restores_it(self):
        from training.restart import RestartTransaction
        from training.runner import _RunLock
        self.manager.set_retention(5, 10000, 10000)
        path = self.root / 'retention.json'
        original = path.read_bytes()
        lock = _RunLock(self.root)
        try:
            relative = self.root.relative_to(PROJECT_ROOT).as_posix()
            with self.assertRaisesRegex(RuntimeError, '未显式 commit'), RestartTransaction(relative, lock):
                self.assertFalse(path.exists())
                self.manager.set_retention(1, 0, 0)
            self.assertEqual(path.read_bytes(), original)
            with RestartTransaction(relative, lock) as transaction:
                self.assertFalse(path.exists())
                transaction.commit()
                self.assertEqual((transaction.archive_dir / 'previous/retention.json').read_bytes(), original)
            self.assertFalse(path.exists())
        finally:
            lock.close()

    def test_strict_resume_updates_are_identical_with_only_storage_policy_changed(self):
        from test.test_training_upgrade import TrainingUpgradeChecks
        from training.acoustic_repair_migration import _same
        fixture = TrainingUpgradeChecks()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        control = deepcopy(fixture.config)
        control.training.max_steps = 6
        control.training.keep_checkpoints = 3
        control.training.permanent_ckpt_start = 2000
        control.training.permanent_ckpt_interval = 2000
        control.training.output_dir = (fixture.fixture.root / 'control').as_posix()
        fixture.train(control)
        expected = fixture.latest(control)
        changed = deepcopy(control)
        changed.training.output_dir = (fixture.fixture.root / 'changed').as_posix()
        # 先真实训练两步并提交完整状态，再仅发布新的存储策略，严格恢复原配置。
        from training.runner import TrainingRunner
        from unittest.mock import patch
        save = TrainingRunner.save
        def stop_after_second_save(runner):
            result = save(runner)
            if runner.progress['step'] == 2:
                raise KeyboardInterrupt('测试完整断点边界')
            return result
        with patch.object(TrainingRunner, 'save', stop_after_second_save), self.assertRaises(KeyboardInterrupt):
            fixture.train(changed)
        before = fixture.latest(changed)
        manager = CheckpointManager(changed.training.output_dir, 3, 2000, 2000)
        manager.set_retention(5, 10000, 10000)
        self.assertEqual(fixture.latest(changed)['metadata']['config_hash'], before['metadata']['config_hash'])
        fixture.train(changed, resume=changed.training.output_dir + '/latest.json')
        actual = fixture.latest(changed)
        for key in ('model', 'ema', 'optimizer', 'ema_state', 'scheduler', 'rng', 'sampler', 'exposure', 'progress'):
            self.assertTrue(_same(expected[key], actual[key]), key)
        self.assertEqual(actual['config'], changed.to_dict())
        self.assertEqual(sorted(int(p.name.split('_')[1]) for p in Path(changed.training.output_dir).glob('step_*.pt')),
                         [2, 3, 4, 5, 6])


if __name__ == '__main__':
    unittest.main()
