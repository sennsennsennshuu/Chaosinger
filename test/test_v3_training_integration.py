"""v3 真训练集成门禁：内部小结构、真实 PCNSF、阶段继承与逐值恢复。

小模型仅为 unittest 内部 dataclass fixture，绝不创建正式小 YAML。缓存、权重和
报告均写在 work；真实预处理样本只读，不改 v2，也不启动正式长训。
"""
from __future__ import annotations

from copy import deepcopy
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
from filelock import FileLock, Timeout

from basics.config import Config, ModelConfig, PROJECT_ROOT, config_fingerprint, load_config
from basics.contract import contract
from preprocessing.v3_cache import V3FeatureCache, FrozenFeatureReader, validate_tables
from preprocessing.v3_features import extract_features
from training.runner import Trainer, _build, _capture_rng
from training.transfer import configure_stage, initialize_transfer
from training.v3_data import V3Dataset, FrameBatchSampler, collate_v3
from utils.checkpoint import CheckpointError, read_checkpoint, atomic_json, file_sha256
from test.test_v3_preprocessing import fixture


# 训练消费者持有独立、完整的新合同夹具，避免依赖其它代理正在迁移的旧测试表。
TABLES = validate_tables({'vocabulary':{'<pad>':0,'test:a':1,'test:b':2,'AP':3,'SP':4},
    'speakers':{'test_singer':0},'languages':{'test':0}})


ROOT = Path('work/v3_gates/training_integration')


def small_config(output, task='variance'):
    """保留真实模型所有路径和 FFN4，只缩小内部测试的宽度/层数。"""
    c = Config(task=task)
    c.model = ModelConfig(hidden_size=16, num_heads=2, encoder_layers=1, state_layers=1,
        phonator_layers=1, flow_layers=1, ffn_multiplier=4, kernel_size=3,
        dropout=.1, drop_path_rate=.1, gradient_checkpointing=True)
    t = c.training
    t.device = t.validation_device = t.teacher_device = 'cpu'
    t.precision = 'fp32'
    t.cpu_threads = t.validation_cpu_threads = 2
    t.devices = 1
    t.max_steps = 6
    t.max_batch_size = 1
    t.max_batch_frames = 4096
    # 故意保留 B=1；正式默认的 K=2 必须在集成入口安全裁剪，不能退回单条配置。
    t.waveform_samples = t.flow_endpoint_samples = 2
    t.num_workers = 0
    t.pin_memory = False
    t.tensorboard = False
    t.accumulate_grad_batches = 2
    t.output_dir = str(output).replace('\\', '/')
    t.log_every = t.save_every = t.validate_every = 100
    t.learning_rate = .00008
    t.warmup_steps = 4
    c.loss.flow_start_step = 0
    c.loss.flow_warmup_steps = 2
    return c


def make_cache(root, *, tables=None, stage='pretrain', quality='high', train_count=3, speaker=0):
    """生成完整真实特征合同；stage 元数据只标记内部夹具的 manifest。"""
    table = deepcopy(TABLES if tables is None else tables)
    values = fixture(seconds=.72)
    pitch_time = np.arange(len(values['pitch']['f0_hz'])) * .01
    log_f0 = np.log2(220.) + (45. / 1200.) * np.sin(2 * np.pi * 6. * pitch_time)
    values['pitch']['log2_f0_hz'] = log_f0.astype(np.float32)
    values['pitch']['f0_hz'] = np.exp2(log_f0).astype(np.float32)
    values['rmvpe'] = {'f0_hz': np.exp2(log_f0).astype(np.float32),
        'voiced': np.ones(len(log_f0), dtype=bool), 'valid_frames': np.ones(len(log_f0), dtype=bool),
        'frame_times_s': pitch_time}
    values['alignment']['speaker_id'] = np.asarray(speaker, np.int64)
    rng = np.random.default_rng(712)
    values['mel'] = rng.normal(-5, .2, values['mel'].shape).astype(np.float32)
    arrays = extract_features(**values)
    cache = V3FeatureCache(str(root), tables=table, dataset_stage=stage, binding={'test_only':True,
        'fixture':'v3_training_random_integration'})
    uids = []
    for split, count in (('train', train_count), ('valid', 1)):
        for i in range(count):
            uid = f'{split}_{i}'
            cache.put(uid, arrays, input_sha256=(str(i+1)*64)[:64], split=split,
                sample_metadata={'dataset_name':'internal_random_fixture','label_mode':'full_label',
                    'quality_tier':quality,'stages':[stage]})
            uids.append(uid)
    cache.mark_complete(uids)
    path = root / 'manifest.json'
    return path.as_posix()



def fixture_trainer(config, manifest, **kwargs):
    """显式 test_only 绑定只供内部单元数据，不冒充当前真实 producer 门禁。"""
    document=json.loads(Path(manifest).read_text(encoding='utf-8'))
    binding=document['binding']
    reader=FrozenFeatureReader(manifest,fixture_binding=binding if binding.get('test_only') else None)
    return Trainer(config,manifest,feature_reader=reader,**kwargs)


def tree_equal(test, left, right, path='root'):
    """逐张量逐值比较完整状态，不能用 loss 接近代替严格恢复。"""
    test.assertIs(type(left), type(right), path)
    if isinstance(left, torch.Tensor):
        test.assertEqual(left.dtype, right.dtype, path)
        test.assertTrue(torch.equal(left, right), path)
    elif isinstance(left, dict):
        test.assertEqual(set(left), set(right), path)
        for key in left:
            tree_equal(test, left[key], right[key], path + '/' + str(key))
    elif isinstance(left, (tuple, list)):
        test.assertEqual(len(left), len(right), path)
        for i, (a,b) in enumerate(zip(left,right)):
            tree_equal(test,a,b,path+'/'+str(i))
    else:
        test.assertEqual(left,right,path)


class TrainingIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        ROOT.mkdir(parents=True, exist_ok=True)
        cls.temp = tempfile.TemporaryDirectory(prefix='fixture_', dir=ROOT)
        cls.root = Path(cls.temp.name).resolve().relative_to(PROJECT_ROOT)
        cls.manifest = make_cache(cls.root / 'cache')
        cls.parent_config = small_config(cls.root / 'parent')
        parent = fixture_trainer(cls.parent_config, cls.manifest, engineering=True)
        cls.parent_initial = deepcopy(parent.model.state_dict())
        parent.run(steps=2)
        cls.parent = (cls.root / 'parent/latest.json').as_posix()

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_variance_two_updates_resume_next_update_exact_across_epoch(self):
        baseline_config = small_config(self.root / 'baseline')
        baseline = fixture_trainer(baseline_config, self.manifest, engineering=True)
        baseline.run(steps=3)
        expected = read_checkpoint(baseline_config.training.output_dir + '/latest.json')
        resumed_config = small_config(self.root / 'resumed')
        first = fixture_trainer(resumed_config, self.manifest, engineering=True)
        first.run(steps=2)
        # 3条/epoch且accumulate=2：第二次更新跨 epoch，不能清掉第三个微步梯度。
        self.assertEqual((first.microbatch, first.sampler.epoch, first.sampler.cursor), (4,1,1))
        resumed = fixture_trainer(resumed_config, self.manifest, engineering=True)
        self.assertEqual(resumed.step, 2)  # 未显式resume也必须恢复同run。
        resumed.run(steps=1)
        actual = read_checkpoint(resumed_config.training.output_dir + '/latest.json')
        for key in ('model','optimizer','ema','ema_updates','schedule','step','microbatch','rank_states'):
            tree_equal(self, expected[key], actual[key], key)
        self.assertTrue(any(not torch.equal(self.parent_initial[k], actual['model'][k])
                            for k in self.parent_initial if self.parent_initial[k].is_floating_point()))

    def test_acoustic_real_pcnsf_two_updates_resume_exact(self):
        configs = [small_config(self.root / name, 'acoustic') for name in ('aco_baseline','aco_resumed')]
        for c in configs:
            c.training.variance_checkpoint = self.parent
            c.training.accumulate_grad_batches = 1
        baseline = fixture_trainer(configs[0], self.manifest, engineering=True)
        baseline.run(steps=3)
        first = fixture_trainer(configs[1], self.manifest, engineering=True)
        first.run(steps=2)
        resumed = fixture_trainer(configs[1], self.manifest, engineering=True)
        resumed.run(steps=1)
        expected = read_checkpoint(configs[0].training.output_dir + '/latest.json')
        actual = read_checkpoint(configs[1].training.output_dir + '/latest.json')
        for key in ('model','optimizer','ema','schedule','rank_states'):
            tree_equal(self,expected[key],actual[key],key)
        for prefix in ('mel.', 'flow.output.', 'source_filter.'):
            self.assertTrue(any(name.startswith(prefix) and not torch.equal(value, expected['ema'][name])
                for name,value in expected['model'].items() if value.is_floating_point()),prefix)

    def test_multisample_coupled_large_budget_accumulation_resume_is_bitwise_exact(self):
        """真实小 ACO/PC-NSF 覆盖 K=2、48/50000 预算、跨 epoch 累积和严格恢复。"""
        from training.waveform_training import choose_windows

        configs = [small_config(self.root / name, 'acoustic')
            for name in ('multi_aco_baseline', 'multi_aco_resumed')]
        for config in configs:
            config.training.variance_checkpoint = self.parent
            config.training.max_batch_size = 48
            config.training.max_batch_frames = 50000
            config.training.oral_gain_probability = 1.
            config.loss.waveform_start_step = config.loss.flow_endpoint_start_step = 0
            config.loss.waveform_warmup_steps = config.loss.flow_endpoint_warmup_steps = 1
        baseline_plan, resumed_plan = [], []

        def recorder(records):
            def choose(mask, config, step, *, samples, rank=0, sample_sequence=0, phrase_mask=None):
                plan = choose_windows(mask, config, step, samples=samples, rank=rank,
                        sample_sequence=sample_sequence, phrase_mask=phrase_mask)
                self.assertEqual(len(plan), 2)
                self.assertEqual(len({index for index, _, _ in plan}), 2)
                records.append((step, rank, sample_sequence, tuple(plan)))
                return plan
            return choose

        with patch('training.waveform_training.choose_windows', side_effect=recorder(baseline_plan)):
            baseline = fixture_trainer(configs[0], self.manifest, engineering=True)
            baseline.run(steps=3)
        with patch('training.waveform_training.choose_windows', side_effect=recorder(resumed_plan)):
            first = fixture_trainer(configs[1], self.manifest, engineering=True)
            first.run(steps=2)
            resumed = fixture_trainer(configs[1], self.manifest, engineering=True)
            self.assertEqual((resumed.step, resumed.microbatch), (2, 4))
            resumed.run(steps=1)
        self.assertEqual(len(baseline_plan), 6)
        self.assertEqual([entry[2] for entry in baseline_plan], list(range(6)))
        self.assertEqual(baseline_plan, resumed_plan)
        expected = read_checkpoint(configs[0].training.output_dir + '/latest.json')
        actual = read_checkpoint(configs[1].training.output_dir + '/latest.json')
        for key in ('model', 'optimizer', 'ema', 'ema_updates', 'schedule', 'step', 'microbatch', 'rank_states'):
            tree_equal(self, expected[key], actual[key], key)

    def test_runner_rejects_non_positive_or_non_integer_coupled_counts(self):
        """工程入口也严格拒绝 bool/浮点数，且失败不能遗留运行目录或独占锁。"""
        for name in ('waveform_samples', 'flow_endpoint_samples'):
            for position, value in enumerate((0, -1, True, 1., '2', None)):
                config = small_config(self.root / f'invalid_{name}_{position}')
                setattr(config.training, name, value)
                with self.subTest(name=name, value=value), self.assertRaisesRegex(ValueError, name + '.*正整数'):
                    fixture_trainer(config, self.manifest, engineering=True)
                self.assertFalse(Path(config.training.output_dir).exists())

    def test_training_gate_retains_external_data_boolean_contract(self):
        """序列化覆盖由 preflight 签发；训练端保留 external_data 布尔键的严格校验。"""
        from training.runner import require_training_gates

        gate_path = self.root / 'serialization_gate.json'
        names = ('unit', 'waveform_gradient', 'onnx_cpu', 'onnx_cuda', 'external_data', 'rmvpe', 'auto_label')
        gate = {'schema_version': 3, 'passed': True, 'source_identity': 'fixture_identity',
            'gates': dict.fromkeys(names, True)}
        with patch('training.runner.artifact_path', return_value=gate_path), \
                patch('training.runner.source_identity', return_value='fixture_identity'):
            atomic_json(gate_path, gate)
            self.assertEqual(require_training_gates(), gate)
            for value in (False, None, 1, 'true'):
                gate['gates']['external_data'] = value
                atomic_json(gate_path, gate)
                with self.subTest(value=value), self.assertRaisesRegex(RuntimeError, 'external_data'):
                    require_training_gates()

    def test_save_rejects_uncommitted_accumulation(self):
        c=small_config(self.root/'partial')
        trainer=fixture_trainer(c,self.manifest,engineering=True)
        try:
            batch=collate_v3([trainer.train[0]])
            terms,_=trainer.loss(batch)
            (terms['total']/2).backward()
            trainer.microbatch=1;trainer.sampler.commit()
            with self.assertRaisesRegex(CheckpointError,'梯度累积'):
                trainer.save()
            self.assertEqual(trainer.step,0)
            self.assertFalse((trainer.output/'latest.json').exists())
        finally:trainer.close()

    def test_ema_validation_preserves_training_rng_raw_weights_and_mode(self):
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
        from basics.contract import STATE_SLICES
        c=small_config(self.root/'validation')
        c.training.tensorboard = True
        c.training.val_with_vocoder = False
        c.training.num_valid_plots = 1
        trainer=fixture_trainer(c,self.manifest,engineering=True)
        try:
            trainer.model.train()
            before=deepcopy(trainer.model.state_dict());rng=_capture_rng(trainer.device)
            result=trainer.validate()
            self.assertEqual((result['samples'],result['weights'],result['device']),(1,'ema','cpu'))
            trainer.writer.flush()
            events = EventAccumulator(str(trainer.output / 'tensorboard')).Reload()
            tags = events.Tags()
            expected = {'duration', 'pitch', 'voicing'} | {'vocal/' + group for group in STATE_SLICES}
            self.assertEqual(set(tags['images']), {'preview/sample_00/' + name for name in expected})
            self.assertFalse(tags['audio'])
            self.assertIn('valid/loss/total', tags['scalars'])
            self.assertEqual(events.Images('preview/sample_00/pitch')[0].width, 1100)
            tree_equal(self,before,trainer.model.state_dict())
            tree_equal(self,rng,_capture_rng(trainer.device))
            self.assertTrue(trainer.model.training)
        finally:trainer.close()

    def test_stage_selection_speaker_extension_and_finetune_resume(self):
        tables=deepcopy(TABLES);tables['speakers']={'new_singer':0,'test_singer':1}
        manifest=make_cache(self.root/'finetune_cache',tables=tables,stage='finetune',speaker=0)
        c=small_config(self.root/'finetune')
        configure_stage(c,'finetune',init_checkpoint=self.parent,target_speakers=['new_singer'])
        trainer=fixture_trainer(c,manifest,engineering=True)
        try:
            saved=read_checkpoint(self.parent)
            self.assertEqual((trainer.step,trainer.microbatch,trainer.ema_updates),(0,0,0))
            self.assertEqual(trainer.optimizer.state_dict()['chain']['completed_steps'],0)
            self.assertEqual((c.training.learning_rate,c.training.warmup_steps),(.00008,4))
            torch.testing.assert_close(trainer.model.speaker.weight[1].cpu(),saved['ema']['speaker.weight'][0],rtol=0,atol=0)
            self.assertEqual(trainer.initialization['added_speakers'],['new_singer'])
            self.assertEqual(trainer.sampler.state_dict()['consumed_batches'],0)
            self.assertEqual(len(trainer.train),3)
            self.assertEqual(trainer.train.tables,tables)
            self.assertEqual(len(trainer.train.tables['speakers']),2)
            self.assertEqual(trainer.train.tables['vocabulary'],TABLES['vocabulary'])
            self.assertEqual(trainer.train.tables['languages'],TABLES['languages'])
        except BaseException:
            trainer.close();raise
        trainer.run(steps=2)
        baseline_c=deepcopy(c);baseline_c.training.output_dir=str(self.root/'finetune_baseline')
        baseline=fixture_trainer(baseline_c,manifest,engineering=True);baseline.run(steps=3)
        resumed=fixture_trainer(c,manifest,engineering=True)
        self.assertEqual(resumed.step,2)
        resumed.run(steps=1)
        expected=read_checkpoint(baseline_c.training.output_dir+'/latest.json')
        actual=read_checkpoint(c.training.output_dir+'/latest.json')
        self.assertEqual(actual['tables'],tables)
        torch.testing.assert_close(actual['model']['speaker.weight'][1],saved['ema']['speaker.weight'][0],rtol=0,atol=0)
        for key in ('model','optimizer','ema','schedule','rank_states'):
            tree_equal(self,expected[key],actual[key],key)

    def test_merged_vocabulary_trains_saves_and_hot_starts_without_dead_rows(self):
        """内部小夹具真实更新并提交checkpoint，覆盖共享表从runner到finetune全过程。"""
        tables=deepcopy(TABLES)
        tables['vocabulary']['test:a_alias']=tables['vocabulary']['test:a']
        tables['merged_phoneme_groups']=[['test:a','test:a_alias']]
        tables=validate_tables(tables)
        parent_manifest=make_cache(self.root/'merged_pretrain_cache',tables=tables)
        parent_config=small_config(self.root/'merged_pretrain')
        parent=fixture_trainer(parent_config,parent_manifest,engineering=True)
        self.assertEqual(parent.model.phone.num_embeddings,tables['vocab_size'])
        self.assertLess(parent.model.phone.num_embeddings,len(tables['vocabulary']))
        parent.run(steps=1)
        checkpoint=(Path(parent_config.training.output_dir)/'latest.json').as_posix()
        payload=read_checkpoint(checkpoint)
        self.assertEqual(payload['tables'],tables)
        target=deepcopy(tables);target['speakers']['added_singer']=1
        target_manifest=make_cache(self.root/'merged_finetune_cache',tables=target,stage='finetune')
        config=small_config(self.root/'merged_finetune')
        configure_stage(config,'finetune',init_checkpoint=checkpoint)
        child=fixture_trainer(config,target_manifest,engineering=True)
        try:
            torch.testing.assert_close(child.model.phone.weight,payload['ema']['phone.weight'],rtol=0,atol=0)
            self.assertEqual(child.train.tables['merged_phoneme_groups'],tables['merged_phoneme_groups'])
            self.assertEqual(child.step,0)
        except BaseException:
            child.close();raise
        child.run(steps=1)
        observed=read_checkpoint(config.training.output_dir+'/latest.json')
        self.assertEqual(observed['tables'],target)
        self.assertEqual(observed['model']['phone.weight'].shape[0],tables['vocab_size'])

    def test_finetune_stage_quality_and_empty_subset_block(self):
        c=small_config(self.root/'empty_finetune')
        configure_stage(c,'finetune',init_checkpoint=self.parent)
        with self.assertRaisesRegex(ValueError,'阶段|stage|筛选后|high'):
            fixture_trainer(c,self.manifest,engineering=True)
        manifest=make_cache(self.root/'low_quality',stage='pretrain',quality='standard')
        with self.assertRaisesRegex(ValueError,'阶段|stage|筛选后|high'):
            fixture_trainer(c,manifest,engineering=True)
        lock=FileLock(str(Path(c.training.output_dir)/'.rank0.train.lock'))
        lock.acquire(timeout=0);lock.release()

    def test_constructor_failure_releases_lock(self):
        c=small_config(self.root/'bad_ctor','acoustic')
        for unused in range(2):
            with self.assertRaisesRegex(ValueError,'教师'):
                fixture_trainer(c,self.manifest,engineering=True)
        lock=FileLock(str(Path(c.training.output_dir)/'.rank0.train.lock'))
        lock.acquire(timeout=0);lock.release()

    def test_unsupported_runtime_options_fail_explicitly(self):
        for option in ('adaptive_resources','gpu_prefetch','async_validation','freezing_enabled'):
            c=small_config(self.root/('unsupported_'+option));setattr(c.training,option,True)
            with self.subTest(option=option),self.assertRaisesRegex(ValueError,'尚未实现'):
                fixture_trainer(c,self.manifest,engineering=True)


    def test_full_resume_rejects_partial_tampered_and_inconsistent_state(self):
        config=deepcopy(self.parent_config)
        payload=read_checkpoint(self.parent)
        mutations={
            'missing_ema':lambda p:p.pop('ema'),
            'old_schema':lambda p:p.update(schema_version=2),
            'config_hash':lambda p:p.update(config_hash='0'*64),
            'config_values':lambda p:p['config']['model'].update(dropout=.2),
            'contract':lambda p:p['state_contract'].update(state_dim=19),
            'rng':lambda p:p['rank_states'][0]['rng'].pop('torch'),
            'sampler':lambda p:p['rank_states'][0]['sampler'].update(cursor=999),
            'ema_clock':lambda p:p.update(ema_updates=0),
            'lr_clock':lambda p:p['schedule'].update(next_learning_rate=.1),
            'partial_accumulation':lambda p:p.update(microbatch=3),
        }
        for name,mutate in mutations.items():
            broken=deepcopy(payload);mutate(broken)
            path=self.root/('bad_'+name+'.pt');torch.save(broken,path)
            with self.subTest(name=name),self.assertRaises((CheckpointError,ValueError,KeyError)):
                fixture_trainer(config,self.manifest,resume=path.as_posix(),engineering=True)

    def test_hot_start_raw_ema_choice_and_reject_structure_tables_or_stage(self):
        tables=deepcopy(TABLES);tables['speakers']['new_singer']=1
        c=small_config(self.root/'hot_choices')
        configure_stage(c,'finetune',init_checkpoint=self.parent)
        source=read_checkpoint(self.parent)
        for use_ema,key in ((True,'ema'),(False,'model')):
            model=_build(c,tables)
            before=torch.get_rng_state().clone()
            report=initialize_transfer(model,self.parent,tables=tables,use_ema=use_ema,engineering=True)
            torch.testing.assert_close(model.phone.weight.detach(),source[key]['phone.weight'],rtol=0,atol=0)
            torch.testing.assert_close(model.speaker.weight[0].detach(),source[key]['speaker.weight'][0],rtol=0,atol=0)
            self.assertTrue(torch.equal(before,torch.get_rng_state()))
            self.assertEqual(report['weights'],key)
        for kind in ('vocabulary','languages','drop_speakers','structure','source_hash'):
            bad_tables=deepcopy(tables);bad_c=deepcopy(c);parent=self.parent
            if kind=='vocabulary':
                old_key=next(key for key in bad_tables['vocabulary'] if ':' in key)
                bad_tables['vocabulary']['test:replacement']=bad_tables['vocabulary'].pop(old_key)
            if kind=='languages':bad_tables['languages']={'other_language':0}
            if kind=='drop_speakers':bad_tables['speakers']={'new_singer':0}
            if kind=='structure':bad_c.model.encoder_layers=2
            if kind=='source_hash':
                broken=deepcopy(source);broken['config']['model']['dropout']=.2
                path=self.root/'tampered_parent.pt';torch.save(broken,path);parent=path.as_posix()
            model=_build(bad_c,bad_tables)
            before=deepcopy(model.state_dict())
            with self.subTest(kind=kind),self.assertRaises((ValueError,CheckpointError)):
                initialize_transfer(model,parent,tables=bad_tables,engineering=True)
            tree_equal(self,before,model.state_dict())

    def test_atomic_latest_failure_preserves_previous_committed_checkpoint(self):
        c=small_config(self.root/'atomic')
        trainer=fixture_trainer(c,self.manifest,engineering=True)
        try:
            trainer.save();latest=trainer.output/'latest.json';before=latest.read_bytes()
            with patch('utils.checkpoint.atomic_json',side_effect=OSError('injected commit failure')):
                with self.assertRaises(OSError):trainer.save()
            self.assertEqual(latest.read_bytes(),before)
            self.assertEqual(read_checkpoint(latest.relative_to(PROJECT_ROOT))['step'],0)
        finally:trainer.close()

    def test_existing_run_without_latest_never_silently_restarts(self):
        c=small_config(self.root/'no_latest');path=Path(c.training.output_dir)
        path.mkdir(parents=True);(path/'run.json').write_text('{}',encoding='utf-8')
        with self.assertRaisesRegex(CheckpointError,'拒绝从零覆盖'):
            fixture_trainer(c,self.manifest,engineering=True)



    def test_failed_optimizer_update_does_not_advance_or_commit_checkpoint(self):
        c=small_config(self.root/'optimizer_failure')
        trainer=fixture_trainer(c,self.manifest,engineering=True)
        with patch.object(trainer.optimizer,'step',side_effect=RuntimeError('injected optimizer failure')):
            with self.assertRaisesRegex(RuntimeError,'injected optimizer failure'):
                trainer.run(steps=1)
        self.assertEqual((trainer.step,trainer.ema_updates),(0,0))
        self.assertFalse((trainer.output/'latest.json').exists())
        self.assertFalse(trainer.lock.is_locked)

    def test_acoustic_ema_validation_has_full_objectives_and_real_tensorboard_media(self):
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
        c=small_config(self.root/'aco_media','acoustic')
        c.training.variance_checkpoint=self.parent
        c.training.tensorboard=True
        c.training.tensorboard_media_interval=1
        c.training.num_valid_plots=1
        trainer=fixture_trainer(c,self.manifest,engineering=True)
        try:
            rng=_capture_rng(trainer.device)
            result=trainer.validate()
            trainer.writer.flush()
            for name in ('mel','macro_envelope','macro_difference','flow','flow_endpoint',
                         'wave_stft','wave_valley','wave_hf_mod','wave_macro','wave_macro_delta','micro_contact'):
                self.assertIn(name,result['losses'])
            events=EventAccumulator(str(trainer.output/'tensorboard'),size_guidance={'audio':0,'images':0})
            tags=events.Reload().Tags()
            self.assertTrue({'preview/sample_00/gt','preview/sample_00/diff','preview/sample_00/aux'}<=set(tags['audio']))
            self.assertIn('preview/sample_00/mel',tags['images'])
            self.assertIn('valid/loss/wave_valley',tags['scalars'])
            tree_equal(self,rng,_capture_rng(trainer.device))
        finally:trainer.close()



    def test_preview_and_validation_use_audio_mask_phase_and_no_counts_collective(self):
        """完整谱面 ODE 保留上下文，监督窗/halo 使用 audio mask；验证不进入计数 collective。"""
        from types import SimpleNamespace
        from modules.neural.split import AcousticSinger
        from modules.neural.acoustic_waveform import FrozenVocoder, render_acoustic_waveform
        from training.waveform_training import coupled_waveform_objectives, audio_visible_mask, choose_window, window_context
        from test.test_v3_coupled_endpoint import enabled_config, example

        config = enabled_config()
        config.model.hidden_size, config.model.num_heads = 16, 2
        config.model.encoder_layers = config.model.state_layers = 1
        config.model.phonator_layers = config.model.flow_layers = 1
        config.model.dropout = config.model.drop_path_rate = 0.
        config.training.tensorboard_media_interval = 1
        config.training.num_valid_plots = 1
        config.training.val_with_vocoder = True
        model = AcousticSinger(config, 8, 1, 1).cpu().eval()
        vocoder = FrozenVocoder(Path(config.vocoder_checkpoint)).cpu()
        batch = example(config, frames=240)
        batch['audio_frame_mask'] = batch['frame_mask'].clone()
        batch['audio_frame_mask'][:, 92:100] = False
        batch['audio_frame_mask'][:, 220:] = False
        # 末尾缺音频但有谱面，完整相位必须保留这一段 F0 扫频边界条件。
        batch['f0'][:, 220:] = 330.
        visible = audio_visible_mask(batch)
        owner = object.__new__(Trainer)
        owner.config, owner.rank, owner.step, owner.microbatch = config, 0, 5, 11
        owner.distributed = True
        previews = []
        owner.monitor = SimpleNamespace(preview=lambda *args, **kwargs: previews.append(kwargs))
        with torch.no_grad():
            output = model(batch)
        _, start, end = choose_window(visible, config, owner.step,
            sample_sequence=owner.microbatch, phrase_mask=batch['frame_mask'])
        first, last = window_context(visible[0], start, end)
        expected_phase = vocoder.generator.source_phase(output['f0'].float())[:, :,
            first * vocoder.generator.upp:last * vocoder.generator.upp]
        phase_calls = []

        def render(*args, **kwargs):
            torch.testing.assert_close(kwargs['phase'], expected_phase, atol=0, rtol=0)
            self.assertTrue(args[6].all())
            self.assertTrue((args[5] <= args[6]).all())
            phase_calls.append(kwargs['phase'])
            return render_acoustic_waveform(*args, **kwargs)

        with torch.no_grad(), patch.object(model.flow, 'endpoint', wraps=model.flow.endpoint) as endpoint, \
                patch('training.runner.render_acoustic_waveform', side_effect=render):
            owner._preview(model, vocoder, output, batch, 0)
        # G：末端无音频的 20 帧仍是模型可见谱面，八步积分必须保留完整 240 帧。
        # 音频 mask 只限制监督窗与声码器 halo，不能拿它裁掉真实模型上下文。
        torch.testing.assert_close(endpoint.call_args.args[3], batch['frame_mask'], atol=0, rtol=0)
        self.assertEqual(endpoint.call_args.args[0].shape[1], 240)
        self.assertTrue(visible[0, first:last].all())
        self.assertLessEqual(last, 220)
        self.assertEqual(len(phase_calls), 2)
        self.assertEqual(len(previews), 1)
        # 外层验证的 _agree 仍由所有 rank 参与；这里只禁止目标内部额外 collective。
        owner.vocoder = vocoder
        with patch('torch.distributed.all_reduce', side_effect=AssertionError('validation called counts collective')), \
                patch('training.runner.supervised_objectives', return_value={'total': output['mel'].sum() * 0}), \
                patch('training.runner.coupled_waveform_objectives', wraps=coupled_waveform_objectives) as coupled:
            with torch.no_grad():
                terms = owner._objectives(model, output, batch, validation=True)
        self.assertFalse(coupled.call_args.kwargs['distributed'])
        self.assertEqual(coupled.call_args.kwargs['sample_sequence'], 11)
        self.assertTrue(torch.isfinite(terms['total']))

    def test_latest_teacher_binds_actual_pt_and_checks_accepted_sha(self):
        from utils.checkpoint import resolve_checkpoint_reference
        source=read_checkpoint(self.parent)
        directory=self.root/'accepted_teacher';directory.mkdir()
        weights=directory/'actual.pt';torch.save(source,weights)
        digest=file_sha256(weights)
        latest=directory/'latest.json'
        atomic_json(latest,{'schema_version':3,'checkpoint':'actual.pt','sha256':digest,'step':source['step']})
        atomic_json(directory/'accepted.json',{'schema_version':3,'accepted':True,'sha256':digest})
        c=small_config(self.root/'teacher_latest','acoustic');c.training.variance_checkpoint=latest.as_posix()
        trainer=fixture_trainer(c,self.manifest,engineering=True)
        try:
            self.assertEqual(trainer.teacher_identity['sha256'],digest)
            self.assertEqual(trainer.teacher_identity['path'],weights.as_posix())
            self.assertNotEqual(digest,file_sha256(latest))
            # 此处只隔离正式384配置构造；验收路径/SHA/真实小VAR加载按正式分支执行。
            trainer.engineering=False
            trainer.config.training.max_steps = source['step']
            with patch('training.runner.config_from_dict',return_value=deepcopy(self.parent_config)):
                trainer._load_teacher()
            atomic_json(directory/'accepted.json',{'accepted':True,'sha256':file_sha256(latest)})
            with patch('training.runner.config_from_dict',return_value=deepcopy(self.parent_config)):
                with self.assertRaisesRegex(CheckpointError,'验收'):
                    trainer._load_teacher()
            actual,sha=resolve_checkpoint_reference(latest)
            self.assertEqual((actual,sha),(weights.resolve(),digest))
        finally:trainer.close()

    def test_teacher_dataset_stage_mismatch_rejected_even_with_same_tables(self):
        source=read_checkpoint(self.parent)
        changed=deepcopy(self.parent_config);changed.training.dataset_stage='finetune'
        source['config']=changed.to_dict();source['config_hash']=config_fingerprint(changed)
        weights=self.root/'wrong_stage_teacher.pt';torch.save(source,weights)
        c=small_config(self.root/'wrong_stage_aco','acoustic');c.training.variance_checkpoint=weights.as_posix()
        with self.assertRaisesRegex(CheckpointError,'dataset_stage'):
            fixture_trainer(c,self.manifest,engineering=True)



    def test_checkpoint_pointer_requires_hash_version_and_matching_step(self):
        payload=read_checkpoint(self.parent)
        directory=self.root/'pointer_negative';directory.mkdir()
        weights=directory/'actual.pt';torch.save(payload,weights)
        valid={'schema_version':3,'checkpoint':'actual.pt','sha256':file_sha256(weights),'step':payload['step']}
        mutations=[lambda d:d.pop('sha256'),lambda d:d.update(schema_version=3.0),
                   lambda d:d.update(step=999),lambda d:d.update(sha256='0'*64),
                   lambda d:d.update(checkpoint='../escape.pt')]
        for index,mutate in enumerate(mutations):
            broken=deepcopy(valid);mutate(broken)
            path=directory/(str(index)+'.json');atomic_json(path,broken)
            with self.subTest(index=index),self.assertRaises(CheckpointError):read_checkpoint(path)



    def test_finetune_stage_plus_resume_and_auto_resume_restore_omitted_provenance(self):
        manifest=make_cache(self.root/'resume_provenance_cache',stage='finetune')
        c=small_config(self.root/'resume_provenance')
        configure_stage(c,'finetune',init_checkpoint=self.parent,use_ema=False,target_speakers=['test_singer'])
        first=fixture_trainer(c,manifest,engineering=True);first.run(steps=2)
        baseline_c=deepcopy(c);baseline_c.training.output_dir=str(self.root/'resume_provenance_baseline')
        baseline=fixture_trainer(baseline_c,manifest,engineering=True);baseline.run(steps=3)
        # 模拟 CLI 只传 --stage finetune --resume，不重复初始化或曝光选项。
        fresh=small_config(self.root/'resume_provenance');configure_stage(fresh,'finetune')
        self.assertIsNone(fresh.training.init_checkpoint)
        self.assertTrue(fresh.training.init_use_ema)
        latest=fresh.training.output_dir+'/latest.json'
        restored=fixture_trainer(fresh,manifest,resume=latest,engineering=True,
                                 resume_explicit_fields={'dataset_stage'})
        self.assertEqual((fresh.training.init_checkpoint,fresh.training.init_use_ema,fresh.training.target_speakers),
                         (self.parent,False,['test_singer']))
        restored.run(steps=1)
        expected=read_checkpoint(baseline_c.training.output_dir+'/latest.json')
        actual=read_checkpoint(latest)
        for key in ('model','optimizer','ema','schedule','rank_states'):
            tree_equal(self,expected[key],actual[key],key)
        # 同目录仅传stage再次运行，也必须在Dataset筛选前恢复原目标曝光。
        automatic=small_config(self.root/'resume_provenance');configure_stage(automatic,'finetune')
        auto=fixture_trainer(automatic,manifest,engineering=True,resume_explicit_fields={'dataset_stage'})
        self.assertEqual((auto.step,automatic.training.init_use_ema,automatic.training.target_speakers),
                         (3,False,['test_singer']))
        auto.close()
        before=Path(latest).read_bytes()
        for fields,changes in (({'init_use_ema'},{'init_use_ema':True}),
                               ({'target_speakers'},{'target_speakers':[]}),
                               ({'dataset_stage'},{'dataset_stage':'pretrain'}),
                               (set(),{'init_checkpoint':'work/different_parent.pt'})):
            rejected=small_config(self.root/'resume_provenance');configure_stage(rejected,'finetune')
            for name,value in changes.items():setattr(rejected.training,name,value)
            with self.subTest(changes=changes),self.assertRaises(CheckpointError):
                fixture_trainer(rejected,manifest,engineering=True,resume_explicit_fields=fields)
            self.assertEqual(Path(latest).read_bytes(),before)



    def test_periodic_endpoint_save_is_one_commit_and_noop_resume_keeps_pointer(self):
        c=small_config(self.root/'one_commit');c.training.save_every=1
        trainer=fixture_trainer(c,self.manifest,engineering=True);trainer.run(steps=1)
        directory=Path(c.training.output_dir)
        self.assertEqual(len(list(directory.glob('*.pt'))),1)
        before=(directory/'latest.json').read_bytes()
        restored=fixture_trainer(c,self.manifest,engineering=True);restored.run(steps=0)
        self.assertEqual((directory/'latest.json').read_bytes(),before)
        self.assertEqual(len(list(directory.glob('*.pt'))),1)



    def test_explicit_resume_without_stage_uses_inferred_output_and_lock(self):
        """真实恢复默认 pretrain→已保存 finetune，旧目录和旧锁均不得被使用。"""
        manifest=make_cache(self.root/'no_stage_cache',stage='finetune')
        stage_root=self.root/'no_stage_outputs'
        fine=small_config(stage_root/'finetune')
        configure_stage(fine,'finetune',init_checkpoint=self.parent,use_ema=False,
                        target_speakers=['test_singer'])
        first=fixture_trainer(fine,manifest,engineering=True);first.run(steps=2)
        latest=fine.training.output_dir+'/latest.json'
        baseline_config=deepcopy(fine)
        baseline_config.training.output_dir=(self.root/'no_stage_baseline').as_posix()
        baseline=fixture_trainer(baseline_config,manifest,engineering=True);baseline.run(steps=3)
        pretrain=stage_root/'pretrain';pretrain.mkdir(parents=True)
        atomic_json(pretrain/'run.json',{'schema_version':3,'run':'pretrain_must_stay_unchanged'})

        def snapshot():
            # 锁文件可能被 Windows 独占，核对其 stat；其余文件逐字节核对。
            return {path.relative_to(pretrain).as_posix():
                ('directory',) if path.is_dir() else
                ('file',path.stat().st_size,path.stat().st_mtime_ns,
                 None if path.suffix=='.lock' else path.read_bytes())
                for path in pretrain.rglob('*')}

        def fixture_stage(config,stage,**kwargs):
            # 保留正式 configure_stage 的完整逻辑，只将固定的正式阶段目录重定向
            # 到当前隔离夹具。测试不得创建/覆盖 work/checkpoints 的正式 run。
            result=configure_stage(config,stage,**kwargs)
            result.training.output_dir=(stage_root/stage).as_posix()
            return result

        with FileLock(str(pretrain/'.rank0.train.lock')):
            before=snapshot()
            fresh=small_config(pretrain);configure_stage(fresh,'pretrain')
            with patch('training.transfer.configure_stage',side_effect=fixture_stage) as infer:
                resumed=fixture_trainer(fresh,manifest,resume=latest,engineering=True)
            infer.assert_called_once()
            try:
                expected_output=(PROJECT_ROOT/stage_root/'finetune').resolve()
                self.assertEqual(fresh.training.dataset_stage,'finetune')
                self.assertEqual((fresh.training.learning_rate,fresh.training.warmup_steps),(.00008,4))
                self.assertEqual(resumed.output,expected_output)
                self.assertEqual(resumed.output,(PROJECT_ROOT/fresh.training.output_dir).resolve())
                self.assertEqual(resumed.manager.output_dir.resolve(),expected_output)
                self.assertEqual(Path(resumed.lock.lock_file).resolve(),expected_output/'.rank0.train.lock')
                self.assertTrue(resumed.lock.is_locked)
                self.assertEqual(resumed.step,2)
            except BaseException:
                resumed.close();raise
            resumed.run(steps=1)
            self.assertEqual(snapshot(),before)
            actual=read_checkpoint(latest)
            expected=read_checkpoint(baseline_config.training.output_dir+'/latest.json')
            for key in ('model','optimizer','ema','schedule','rank_states'):
                tree_equal(self,expected[key],actual[key],key)
            self.assertEqual(actual['step'],3)
            # 已有 finetune 进程持锁时必须拒绝；不能拿另一个 pretrain 锁绕过互斥。
            with FileLock(str(expected_output/'.rank0.train.lock')) as occupied:
                another=small_config(pretrain);configure_stage(another,'pretrain')
                with patch('training.transfer.configure_stage',side_effect=fixture_stage):
                    with self.assertRaises(Timeout):
                        fixture_trainer(another,manifest,resume=latest,engineering=True)
                self.assertTrue(occupied.is_locked)
            self.assertEqual(snapshot(),before)

    def test_save_rejects_output_changed_after_lock_without_writing_either_run(self):
        """运行中配置被改时立即拒绝，不能让 manager 与日志/锁写到两个目录。"""
        c=small_config(self.root/'bound_output')
        trainer=fixture_trainer(c,self.manifest,engineering=True)
        try:
            trainer.save()
            latest=trainer.output/'latest.json';before=latest.read_bytes()
            changed=self.root/'unexpected_output'
            c.training.output_dir=changed.as_posix()
            with self.assertRaisesRegex(CheckpointError,'输出目录|锁'):
                trainer.save()
            self.assertEqual(latest.read_bytes(),before)
            self.assertFalse(changed.exists())
            self.assertTrue(trainer.lock.is_locked)
        finally:trainer.close()



    def test_checkpoint_committed_before_lock_requires_fresh_resume_resolution(self):
        """用真实另一训练器模拟解析之后、拿锁之前刚提交的 latest，不能二次改选。"""
        c=small_config(self.root/'late_checkpoint')
        target=(PROJECT_ROOT/c.training.output_dir/'.rank0.train.lock').resolve()
        original_acquire=FileLock.acquire
        committed=[]
        def commit_before_acquire(lock,*args,**kwargs):
            if not committed and Path(lock.lock_file).resolve()==target:
                committed.append(True)
                # 先前解析时目录为空；另一个真实小训练器此时完成一次更新并释放锁。
                winner=fixture_trainer(deepcopy(c),self.manifest,engineering=True)
                winner.run(steps=1)
            return original_acquire(lock,*args,**kwargs)
        with patch.object(FileLock,'acquire',new=commit_before_acquire):
            with self.assertRaisesRegex(CheckpointError,'解析后.*latest'):
                fixture_trainer(c,self.manifest,engineering=True)
        latest=Path(c.training.output_dir)/'latest.json'
        self.assertEqual(read_checkpoint(latest)['step'],1)
        lock=FileLock(str(target));lock.acquire(timeout=0);lock.release()
        # 重新执行时，完整解析发生在拿锁前，应正常严格恢复已有成功更新。
        retry=fixture_trainer(c,self.manifest,engineering=True)
        self.assertEqual(retry.step,1)
        retry.close()


if __name__=='__main__':unittest.main()
