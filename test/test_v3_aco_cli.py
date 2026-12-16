"""正式 ACO 入口的阶段、验收和交接测试。所有训练文件均在内存中，禁止启动训练。"""
import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import call, patch

import torch

from basics.config import PROJECT_ROOT, config_fingerprint, load_config
from basics.contract import contract
from scripts import train_aco as cli
from training.transfer import configure_stage
from utils.checkpoint import stable_hash


class AcousticCliTests(unittest.TestCase):
    def setUp(self):
        # 保留真实配置、阶段选择、索引解析与 SHA256 计算。隔离已有工作目录和训练进程。
        self.files = {}
        original_open, original_is_file = Path.open, Path.is_file

        def simulated(path):
            key = path.relative_to(PROJECT_ROOT) if path.is_absolute() and path.is_relative_to(PROJECT_ROOT) else path
            if key.parts[:2] in (('work', 'checkpoints'), ('artifacts', 'weights'), ('data', 'binary')):
                return key
            return None

        def open_file(path, mode='r', *args, **kwargs):
            key = simulated(path)
            if key is None:
                return original_open(path, mode, *args, **kwargs)
            if key not in self.files:
                raise FileNotFoundError(key.as_posix())
            data = self.files[key]
            return io.BytesIO(data) if 'b' in mode else io.StringIO(data.decode('utf-8'))

        def is_file(path, *args, **kwargs):
            key = simulated(path)
            return key in self.files if key is not None else original_is_file(path, *args, **kwargs)

        self.enterContext(patch.object(Path, 'open', open_file))
        self.enterContext(patch.object(Path, 'is_file', is_file))
        self.enterContext(patch.dict(os.environ, WORLD_SIZE='1', LOCAL_RANK='0'))
        self.out = self.enterContext(contextlib.redirect_stdout(io.StringIO()))
        self.err = self.enterContext(contextlib.redirect_stderr(io.StringIO()))
        self.gates = self.enterContext(patch.object(cli, 'require_training_gates'))
        self.device = self.enterContext(patch.object(cli, 'require_fast_device'))
        self.process = self.enterContext(patch.object(cli.subprocess, 'run'))
        self.trainer = self.enterContext(patch.object(cli, 'FastAcousticTrainer'))
        self.trainer.return_value.valid = [0, 1]
        self.trainer.return_value.run.return_value = {'task': 'acoustic'}
        self.read = self.enterContext(patch.object(cli, 'read_checkpoint'))
        self.enterContext(patch.object(cli, 'execution_identity', return_value='fast'))
        self.enterContext(patch.object(cli, '_training_identity', return_value='dense'))
        self.teachers = {}
        for stage, step in (('pretrain', 50000), ('finetune', 80000)):
            self.files[Path(f'data/binary/index_{stage}.json')] = b'{}'
            path, sha = self.commit('variance', stage, step)
            self.teachers[stage] = path, sha
            self.document(Path(path).parent / 'accepted.json', {'accepted': True, 'sha256': sha})

    def document(self, path, value):
        self.files[Path(path)] = json.dumps(value, ensure_ascii=False).encode('utf-8')

    def commit(self, task, stage, step):
        directory = Path('work/checkpoints') / task / stage
        # 文件名不可由步数猜测，验收摘要必须是实际 PT 的摘要。
        path = directory / f'{task}_{stage}_真实提交.pt'
        data = f'{task}/{stage}/{step}'.encode()
        self.files[path] = data
        sha = hashlib.sha256(data).hexdigest()
        self.document(directory / 'latest.json', {'schema_version': 3, 'checkpoint': path.name,
                                                  'step': step, 'sha256': sha})
        return path.as_posix(), sha

    def test_both_is_ordered_and_stops_on_failed_pretrain(self):
        cli.main(['--stage', 'both', '--from-dense'])
        base = [sys.executable, '-B', '-u', '-m', 'scripts.train_aco', '--stage']
        self.assertEqual(self.process.call_args_list, [
            call([*base, 'pretrain', '--from-dense'], check=True), call([*base, 'finetune'], check=True)])
        self.process.reset_mock()
        self.process.side_effect = subprocess.CalledProcessError(1, base)
        with self.assertRaises(subprocess.CalledProcessError):
            cli.main(['--stage', 'both'])
        self.process.assert_called_once_with([*base, 'pretrain'], check=True)
        self.trainer.assert_not_called()

    def test_check_both_requires_approved_teachers_but_no_future_aco(self):
        cli.main(['--stage', 'both', '--check'])
        rows = [json.loads(line) for line in self.out.getvalue().splitlines()]
        self.assertEqual([(r['stage'], r['start'], r['end'], r['updates']) for r in rows],
                         [('pretrain', 0, 50000, 50000), ('finetune', 50000, 80000, 30000)])
        self.assertEqual([r['variance_checkpoint'] for r in rows], [item[0] for item in self.teachers.values()])
        # 预检读取正式 YAML，避免修改公共默认值时把 VAR 或精调也意外改错。
        self.assertEqual([(r['validate_every'], r['save_every']) for r in rows], [(10000, 1000)] * 2)
        self.assertEqual(load_config('configs/variance.yaml').training.validate_every, 2000)
        self.device.assert_called_once_with(torch.device('cuda', 0), load_config('configs/acoustic.yaml').model.hidden_size)
        self.gates.assert_called_once_with()
        self.document('work/checkpoints/variance/finetune/accepted.json', {'accepted': True, 'sha256': '0' * 64})
        with self.assertRaises(SystemExit):
            cli.main(['--stage', 'both', '--check'])
        self.assertIn('accepted.json', self.err.getvalue())
        self.read.assert_not_called()
        self.trainer.assert_not_called()
        self.process.assert_not_called()

    def test_wrong_teacher_or_gate_fails_before_construction(self):
        self.gates.side_effect = RuntimeError('门禁未通过')
        with self.assertRaisesRegex(RuntimeError, '门禁'):
            cli.main(['--stage', 'pretrain'])
        self.gates.side_effect = None
        path, sha = self.teachers['pretrain']
        self.document(Path(path).parent / 'accepted.json', {'accepted': False, 'sha256': sha})
        with self.assertRaisesRegex(RuntimeError, 'accepted.json'):
            cli.main(['--stage', 'pretrain'])
        self.commit('variance', 'pretrain', 49999)
        with self.assertRaisesRegex(RuntimeError, '50000'):
            cli.main(['--stage', 'pretrain'])
        self.trainer.assert_not_called()

    def test_dense_switch_requires_an_unfinished_checkpoint_in_selected_stage(self):
        self.commit('acoustic', 'pretrain', 1500)
        for step in (None, 49999, 50000, 80000):
            if step is not None:
                self.commit('acoustic', 'finetune', step)
            with self.subTest(step=step), self.assertRaises(SystemExit):
                cli.main(['--stage', 'finetune', '--from-dense'])
        self.trainer.assert_not_called()

    def test_check_rejects_corrupt_resume_without_deserializing_it(self):
        path, _ = self.commit('acoustic', 'pretrain', 1500)
        self.files[Path(path)] = b'corrupt'
        with self.assertRaises(SystemExit):
            cli.main(['--stage', 'pretrain', '--from-dense', '--check'])
        self.assertIn('摘要不符', self.err.getvalue())
        self.read.assert_not_called()
        self.trainer.assert_not_called()
        self.process.assert_not_called()

    def test_single_stage_binds_teacher_resume_and_parent_ema(self):
        parent = 'work/checkpoints/acoustic/pretrain/实际父权重.pt'
        for stage, step, dense in (('pretrain', None, False), ('pretrain', 300, True),
                                   ('finetune', None, False), ('finetune', 51000, True), ('finetune', 52000, False)):
            with self.subTest(stage=stage, step=step), patch.object(cli, 'completed', return_value=parent) as done:
                if step is not None:
                    self.commit('acoustic', stage, step)
                cli.main(['--stage', stage] + (['--from-dense'] if dense else []))
                (cfg, manifest), kwargs = self.trainer.call_args
                self.assertEqual(manifest, f'data/binary/index_{stage}.json')
                self.assertEqual(cfg.training.variance_checkpoint, self.teachers[stage][0])
                self.assertEqual(cfg.training.init_checkpoint, parent if stage == 'finetune' else None)
                self.assertTrue(cfg.training.init_use_ema)
                self.assertEqual(kwargs['resume'], f'work/checkpoints/acoustic/{stage}/latest.json' if step else None)
                self.assertIs(kwargs['from_dense'], dense)
                self.assertEqual(kwargs['resume_explicit_fields'], {'dataset_stage', 'init_checkpoint', 'init_use_ema'})
                if stage == 'finetune':
                    self.assertEqual(done.call_args_list[0].args, ('pretrain',))
                done.assert_called_with(stage, expected_samples=2)
        self.assertEqual(self.trainer.return_value.close.call_count, 5)

    def endpoint(self, stage):
        parent, init = None, None
        if stage == 'finetune':
            parent, parent_sha = self.commit('acoustic', 'pretrain', 50000)
            init = {'kind': 'pretrain_to_finetune', 'source': parent, 'source_sha256': parent_sha,
                    'source_step': 50000, 'initial_global_step': 50000, 'weights': 'ema'}
        step, updates = (80000, 30000) if parent else (50000, 50000)
        source, sha = self.commit('acoustic', stage, step)
        teacher, teacher_sha = self.teachers[stage]
        cfg = configure_stage(load_config('configs/acoustic.yaml'), stage, init_checkpoint=parent)
        cfg.training.variance_checkpoint = teacher
        directory = Path(source).parent
        final = Path(f'artifacts/weights/acoustic/{stage}/step_{step:09d}_{sha[:16]}.pt')
        self.files[final] = self.files[Path(source)]
        record = {'schema_version': 3, 'state_contract': contract(), 'source_identity': 'dense',
                  'config': cfg.to_dict(), 'config_hash': config_fingerprint(cfg),
                  'tables': {'speakers': {'测试': 0}}, 'data_identity': 'frozen'}
        self.document(directory / 'run.json', record)
        validation = {'schema_version': 3, 'step': step, 'samples': 2, 'weights': 'ema',
                      'losses': {'total': 0.1}, 'physical_metrics': {'prediction_waveform_available': True},
                      'physical_samples': [{}, {}]}
        self.document(directory / 'validation_latest.json', validation)
        count = updates * cfg.training.accumulate_grad_batches
        payload = {**record, 'source_identity': 'fast', 'task': 'acoustic', 'step': step,
            'training_state_version': 3, 'world_size': 1, 'initialization': init,
            'model': {'w': torch.ones(1)}, 'ema': {'w': torch.zeros(1)}, 'microbatch': count,
            'accumulation': cfg.training.accumulate_grad_batches, 'ema_updates': updates // cfg.training.ema_update_every,
            'schedule': {'completed_steps': updates}, 'rank_states': [{'rank': 0, 'sampler': {'consumed_batches': count}}],
            'teacher_identity': {'path': teacher, 'sha256': teacher_sha, 'dataset_stage': stage,
                                 'tables_hash': stable_hash(record['tables']), 'weights': 'ema'}}
        self.read.return_value = payload
        return source, final, payload, validation

    def test_dense_parent_is_only_valid_for_existing_finetune(self):
        source, _, payload, _ = self.endpoint('pretrain')
        self.assertEqual(cli.completed('pretrain'), source)
        payload['source_identity'] = 'dense'
        with self.assertRaisesRegex(RuntimeError, '执行源码'):
            cli.main(['--stage', 'finetune'])
        self.trainer.assert_not_called()
        self.assertEqual(cli.completed('pretrain', allow_dense_parent=True), source)
        payload['source_identity'] = 'other'
        with self.assertRaisesRegex(RuntimeError, '执行源码'):
            cli.completed('pretrain', allow_dense_parent=True)

    def test_finetune_endpoint_checks_local_clocks_ema_teacher_parent_and_publication(self):
        source, final, payload, validation = self.endpoint('finetune')
        directory = Path(source).parent
        self.assertEqual(cli.completed('finetune', expected_samples=2), source)
        self.read.assert_called_once_with(source)
        for target, key, bad in ((payload, 'source_identity', 'dense'), (payload, 'ema_updates', 80000),
                                 (payload, 'ema', {}), (payload['teacher_identity'], 'sha256', '0' * 64),
                                 (payload['initialization'], 'source_sha256', '0' * 64),
                                 (payload['initialization'], 'weights', 'model')):
            with self.subTest(key=key), patch.dict(target, {key: bad}), self.assertRaises((ValueError, RuntimeError)):
                cli.completed('finetune')
        with self.assertRaisesRegex(RuntimeError, '全量'):
            cli.completed('finetune', expected_samples=3)
        self.document(directory / 'validation_latest.json', {**validation, 'losses': {'total': float('nan')}})
        with self.assertRaisesRegex(RuntimeError, '全量'):
            cli.completed('finetune')
        self.files[final] = b'corrupt'
        with self.assertRaisesRegex(RuntimeError, '成品'):
            cli.completed('finetune')


if __name__ == '__main__':
    unittest.main()
