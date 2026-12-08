"""严格 schema3 正式训练入口及可逐值恢复的更新事务。

模型、优化器、EMA、随机数与整句采样游标共同提交；只有完成的更新才推进
调度。数据读取、教师条件与同步验证明确传播错误，不复用旧控制或迁移执行器。
"""
from __future__ import annotations

from contextlib import nullcontext
from copy import deepcopy
from datetime import timedelta
import json
import os
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from filelock import FileLock

from basics.config import (PROJECT_ROOT, ModelConfig, artifact_path, config_fingerprint,
                           config_from_dict, project_path)
from basics.contract import contract, require_contract
from basics.phonemes import vocabulary_size
from modules.neural.split import VarianceSinger, AcousticSinger
from modules.neural.acoustic_waveform import FrozenVocoder, render_acoustic_waveform
from training.v3_data import V3Dataset, FrameBatchSampler, collate_v3
from training.physical_objective import supervised_objectives
from training.context import loss_frame_mask
from training.waveform_training import coupled_waveform_objectives, choose_window, window_context
from training.transfer import configure_stage, resolve_resume_provenance, initialize_transfer
from training.optimizers import build_optimizer, learning_rate_for_update, validate_optimizer_state
from utils.checkpoint import (CheckpointManager, CheckpointError, restore_rng_state, cpu_tree,
                              read_checkpoint, resolve_checkpoint_reference, stable_hash, atomic_json, file_sha256)


def source_identity():
    """全树验收身份，保留 scripts.preflight 依赖的公开入口。"""
    # 根依赖清单同样属于工程门禁身份；缺失或改动必须使旧验收失效。
    # _training_identity 不枚举此清单，避免仅依赖声明变化影响已训练断点。
    files = {'requirements.txt': file_sha256(PROJECT_ROOT / 'requirements.txt')}
    for directory in ('basics', 'modules', 'training', 'preprocessing', 'inference',
                      'deployment', 'scripts', 'utils', 'test', 'configs'):
        for path in (PROJECT_ROOT / directory).rglob('*'):
            if path.is_file() and '__pycache__' not in path.parts and path.suffix in ('.py', '.yaml', '.ps1'):
                relative = path.relative_to(PROJECT_ROOT).as_posix()
                if relative != 'configs/cloud.yaml':
                    files[relative] = file_sha256(path)
    # 合并组合法性由真实词典决定；词典内容变化必须使本地门禁失效。
    # 只纳入项目词典文本，不枚举 checkpoints 或其它外部模型资产。
    for path in (PROJECT_ROOT / 'dictionaries').rglob('*.txt'):
        if path.is_file():
            files[path.relative_to(PROJECT_ROOT).as_posix()] = file_sha256(path)
    return stable_hash(files)


def _training_identity():
    """只绑定训练实际执行的源码；文档、部署及无引用脚本清理不改变续训语义。"""
    names = [path for folder in ('basics', 'modules') for path in (PROJECT_ROOT / folder).rglob('*.py')]
    names += [PROJECT_ROOT / name for name in ('training/runner.py', 'training/v3_data.py',
        'training/physical_objective.py', 'training/context.py', 'training/transfer.py', 'training/optimizers.py', 'training/waveform_training.py',
        'training/waveform_losses.py', 'utils/checkpoint.py')]
    return stable_hash({path.relative_to(PROJECT_ROOT).as_posix(): file_sha256(path) for path in names})


def require_training_gates():
    path = artifact_path('artifacts/v3_gates/local_acceptance.json')
    if not path.is_file():
        raise RuntimeError('正式训练被阻止：请先完成 scripts.preflight 本地验收')
    gate = json.loads(path.read_text(encoding='utf-8'))
    if gate.get('schema_version') != 3 or gate.get('passed') is not True or gate.get('source_identity') != source_identity():
        raise RuntimeError('正式训练门禁未通过或全树源码身份已变化')
    for name in ('unit', 'waveform_gradient', 'onnx_cpu', 'onnx_cuda', 'external_data', 'rmvpe', 'auto_label'):
        if gate.get('gates', {}).get(name) is not True:
            raise RuntimeError('缺少正式门禁：' + name)
    return gate


def _to(batch, device):
    return {name: value.to(device, non_blocking=True) if isinstance(value, torch.Tensor) else value
            for name, value in batch.items()}


def _build(config, tables):
    """公开构造 API；小结构只能由内部测试直接构造 dataclass，不能读取小档 YAML。"""
    if config.task not in ('variance', 'acoustic'):
        raise ValueError('模型任务必须为 variance/acoustic')
    cls = VarianceSinger if config.task == 'variance' else AcousticSinger
    # 跨语种等价音素保留多个键，但只占一行；禁止按键数产生未训练的空闲行。
    return cls(config, vocabulary_size(tables['vocabulary']), len(tables['speakers']), len(tables['languages']))


def _capture_rng(device):
    """CPU 测试不初始化 CUDA；DDP 每个 rank 只保存自己的 CUDA 随机流。"""
    state = np.random.get_state()
    return {'python': random.getstate(), 'numpy_name': state[0],
        'numpy_keys': torch.from_numpy(state[1].astype(np.int64)), 'numpy_pos': state[2],
        'numpy_has_gauss': state[3], 'numpy_cached_gauss': state[4],
        'torch': torch.get_rng_state(), 'cuda': [],
        'device_cuda': torch.cuda.get_rng_state(device) if device.type == 'cuda' else None}


def _restore_rng(state, device):
    restore_rng_state({key: value for key, value in state.items() if key != 'device_cuda'})
    if device.type == 'cuda':
        torch.cuda.set_rng_state(state['device_cuda'], device)


def _validate_rng(state, device):
    expected = {'python', 'numpy_name', 'numpy_keys', 'numpy_pos', 'numpy_has_gauss',
                'numpy_cached_gauss', 'torch', 'cuda', 'device_cuda'}
    if not isinstance(state, dict) or set(state) != expected or state['cuda'] != []:
        raise CheckpointError('随机数状态缺失或包含旧多设备格式')
    try:
        random.Random().setstate(state['python'])
        np.random.RandomState().set_state((state['numpy_name'], state['numpy_keys'].numpy().astype(np.uint32),
            state['numpy_pos'], state['numpy_has_gauss'], state['numpy_cached_gauss']))
        if (state['numpy_name'] != 'MT19937' or state['numpy_keys'].shape != (624,)
                or state['numpy_keys'].dtype != torch.int64 or (state['numpy_keys'] < 0).any()
                or (state['numpy_keys'] > 2**32 - 1).any()
                or type(state['numpy_pos']) is not int or not 0 <= state['numpy_pos'] <= 624
                or type(state['numpy_has_gauss']) is not int or state['numpy_has_gauss'] not in (0, 1)
                or not np.isfinite(state['numpy_cached_gauss'])
                or (state['python'][2] is not None and not np.isfinite(state['python'][2]))):
            raise ValueError('NumPy/Python 随机流字段损坏')
        torch.Generator().set_state(state['torch'])
        cuda = state['device_cuda']
        if device.type == 'cuda':
            torch.Generator(device=device).set_state(cuda)
        elif cuda is not None:
            raise ValueError('CPU 恢复不接受 CUDA 随机流')
    except Exception as error:
        raise CheckpointError('随机数状态非法') from error


class _TrainingGraph(nn.Module):
    """DDP 包装完整目标图，包含 Flow/八步终点；只返回真实参与反向的损失。"""
    def __init__(self, owner):
        super().__init__()
        self.model = owner.model
        object.__setattr__(self, 'owner', owner)
        self.last_output = None

    def forward(self, batch):
        output = self.model(batch)
        self.last_output = output
        return self.owner._objectives(self.model, output, batch)


class Trainer:
    def __init__(self, config, manifest, *, resume=None, engineering=False, feature_reader=None, resume_explicit_fields=()):
        self.lock = self.monitor = self.writer = None
        self.owns_group = False
        self.closed = False
        self.old_threads = torch.get_num_threads()
        self.config, self.engineering = config, engineering
        try:
            self._initialize(config, manifest, resume, feature_reader, resume_explicit_fields)
        except BaseException:
            self.close()
            raise

    def _agree(self, error, stage):
        """在下一次同步反向前传播各 rank 的本地异常，验证错误也不能困住其余 rank。"""
        message = None if error is None else f'{type(error).__name__}: {error}'
        if self.distributed:
            errors = [None] * self.world_size
            torch.distributed.all_gather_object(errors, message)
            if any(value is not None for value in errors):
                raise RuntimeError(f'{stage} 分布式失败：{errors}') from error
        elif error is not None:
            raise error

    def _device(self, value):
        if value == 'auto':
            return self.device
        if value == 'cuda':
            return torch.device('cuda', self.local_rank)
        result = torch.device(value)
        if result.type == 'cuda' and not torch.cuda.is_available():
            raise RuntimeError('配置要求 CUDA，但真实 CUDA 不可用')
        return result

    def _assert_output_binding(self):
        """有效配置、日志目录、独占锁和检查点管理器必须始终指向同一运行目录。

        阶段推断可能改变 output_dir，因此只有完成来源解析后才可绑定目录。
        绑定之后若配置被修改，必须报错；不能让权重、日志和锁分散到不同 run。
        """
        effective = artifact_path(self.config.training.output_dir)
        if effective != self.output:
            raise CheckpointError('有效输出目录与已绑定的运行目录不一致')
        expected_lock = self.output / f'.rank{self.rank}.train.lock'
        if (self.lock is None or not self.lock.is_locked
                or Path(self.lock.lock_file).resolve() != expected_lock.resolve()):
            raise CheckpointError('输出目录没有匹配的当前 rank 独占锁')
        manager = getattr(self, 'manager', None)
        if manager is not None and manager.output_dir.resolve() != self.output:
            raise CheckpointError('检查点管理器与已锁定输出目录不一致')

    def _initialize(self, config, manifest, resume, feature_reader, resume_explicit_fields):
        t = config.training
        self.distributed = False
        self.rank = int(os.environ.get('RANK', '0'))
        self.local_rank = int(os.environ.get('LOCAL_RANK', '0'))
        self.world_size = int(os.environ.get('WORLD_SIZE', '1'))
        self.device = torch.device('cuda', self.local_rank) if t.device == 'cuda' or (
            t.device == 'auto' and torch.cuda.is_available()) else torch.device('cpu')
        if self.device.type == 'cuda':
            if not torch.cuda.is_available():
                raise RuntimeError('配置要求 CUDA，但真实 CUDA 不可用')
            torch.cuda.set_device(self.device)
        if self.world_size > 1:
            if not torch.distributed.is_initialized():
                backend = t.distributed_backend
                if backend == 'auto':
                    backend = 'nccl' if self.device.type == 'cuda' and os.name != 'nt' else 'gloo'
                torch.distributed.init_process_group(backend, timeout=timedelta(seconds=180))
                self.owns_group = True
            self.rank, self.world_size = torch.distributed.get_rank(), torch.distributed.get_world_size()
            self.distributed = True
        error = None
        try:
            if feature_reader is not None and not self.engineering:
                raise ValueError('正式入口不接受测试 reader 注入')
            if not self.engineering:
                config_from_dict(config.to_dict())
                require_training_gates()
            unsupported = [name for name in ('adaptive_resources', 'gpu_prefetch', 'async_validation', 'freezing_enabled') if getattr(t, name)]
            if unsupported or t.frozen_params:
                raise ValueError('新 v3 入口尚未实现这些选项，必须显式关闭：' + ','.join(unsupported or ['finetune/freezing 参数']))
            if t.flow_endpoint_execution != 'direct_trimmed':
                raise ValueError('当前入口仅实现 direct_trimmed 的完整句八步终点')
            if t.waveform_samples != 1 or t.flow_endpoint_samples != 1:
                raise ValueError('当前每步 coupled 计划只允许一条完整句和一个真实中心窗')
            if t.precision not in ('bf16', 'fp32'):
                raise ValueError('新 v3 入口只支持 bf16/fp32；未实现 FP16 GradScaler')
            if type(t.devices) is int and t.devices != self.world_size:
                raise ValueError('training.devices 与实际 WORLD_SIZE 不一致，请使用 torchrun 启动多卡')
            # 来源/阶段只在绑定运行目录前解析一次；此后禁止改变输出目标。
            resume, resume_payload = resolve_resume_provenance(config, resume,
                explicit_fields=resume_explicit_fields)
            self.validation_device = self._device(t.validation_device)
            self.teacher_device = self._device(t.teacher_device)
            if t.cpu_threads:
                torch.set_num_threads(t.cpu_threads)
            random.seed(t.seed + self.rank)
            np.random.seed((t.seed + self.rank) % 2**32)
            torch.manual_seed(t.seed + self.rank)
            self.output = artifact_path(t.output_dir)
            self.output.mkdir(parents=True, exist_ok=True)
            self.lock = FileLock(str(self.output / f'.rank{self.rank}.train.lock'))
            self.lock.acquire(timeout=0)
            self._assert_output_binding()
            latest = self.output / 'latest.json'
            if resume is None and latest.exists():
                # 解析与拿锁之间若有别的进程提交新点，拒绝沿用旧决策重训；
                # 重新启动会在拿锁前完整验签并解析这个 latest。
                raise CheckpointError('解析后输出目录出现新的 latest，请重新启动以严格恢复')
            if resume is None and any(path.name == 'run.json' or path.suffix == '.pt' for path in self.output.iterdir()):
                raise CheckpointError('输出目录已有 run/权重但缺 latest，拒绝从零覆盖；请显式指定完整恢复点')
            self.train = V3Dataset(manifest, split='train', stage=t.dataset_stage,
                target_speakers=t.target_speakers, reader=feature_reader, config=config)
            self.valid = V3Dataset(manifest, split='valid', tables=self.train.tables, reader=self.train.reader,
                                   stage=t.dataset_stage, target_speakers=t.target_speakers, config=config)
            self.data_identity = stable_hash({'reader': self.train.reader.identity,
                'train': self.train.identity, 'valid': self.valid.identity,
                'dataset_config_sha256': file_sha256(project_path(config.dataset_config))})
            self.code_identity = _training_identity()
            self.model = _build(config, self.train.tables).to(self.device)
            self.initialization = None
            if resume is None and t.dataset_stage == 'finetune':
                if not t.init_checkpoint:
                    raise CheckpointError('首次 finetune 必须提供 pretrain init_checkpoint')
                self.initialization = initialize_transfer(self.model, t.init_checkpoint, tables=self.train.tables,
                    use_ema=t.init_use_ema, engineering=self.engineering)
            elif resume is None and t.init_checkpoint:
                raise CheckpointError('pretrain 不接受跨阶段初始化')
            self.optimizer = build_optimizer(self.model, config)
            self.sampler = FrameBatchSampler(self.train.budget_lengths, t.max_batch_frames, t.max_batch_size,
                t.seed, rank=self.rank, world_size=self.world_size, epoch_indices=True)
            self.step = self.microbatch = self.ema_updates = 0
            self.last_saved_step = None
            self.teacher = self.vocoder = None
            self.teacher_identity = None
            if config.task == 'acoustic':
                self._load_teacher()
                self.vocoder = FrozenVocoder(project_path(config.vocoder_checkpoint)).to(self.device)
            self.manager = CheckpointManager(t.output_dir, t.keep_checkpoints,
                t.permanent_ckpt_start, t.permanent_ckpt_interval)
            self._assert_output_binding()
        except BaseException as caught:
            error = caught
        self._agree(error, '构造数据/模型/教师')
        self.graph = _TrainingGraph(self)
        self.wrapped = torch.nn.parallel.DistributedDataParallel(self.graph,
            device_ids=[self.local_rank] if self.device.type == 'cuda' else None,
            broadcast_buffers=False, find_unused_parameters=True) if self.distributed else self.graph
        # 参数广播后才初始化 EMA，防止各 rank 的不同初始化种子污染 EMA。
        self.ema = cpu_tree(self.model.state_dict())
        self.optimizer.zero_grad(set_to_none=True)
        error = None
        try:
            if resume is not None:
                self.restore(resume, payload=resume_payload)
            restored_rng = _capture_rng(self.device)
            if t.tensorboard and self.rank == 0:
                from training.tensorboard import Monitor
                self.monitor = Monitor(self.output / 'tensorboard', purge_step=self.step if resume else None)
                self.writer = self.monitor.writer
            if self.rank == 0 and not (self.output / 'run.json').exists():
                atomic_json(self.output / 'run.json', {'schema_version': 3, 'config': config.to_dict(),
                    'config_hash': config_fingerprint(config), 'tables': self.train.tables,
                    'state_contract': contract(), 'source_identity': self.code_identity,
                    'data_identity': self.data_identity, 'parameters': sum(p.numel() for p in self.model.parameters())})
            _restore_rng(restored_rng, self.device)
        except BaseException as caught:
            error = caught
        self._agree(error, '恢复与监控初始化')

    def _load_teacher(self):
        """教师使用自己保存的结构和根契约，设备由硬件 overlay 明确决定。"""
        t = self.config.training
        if t.acoustic_condition_mode != 'online':
            raise ValueError('embedded 缓存尚无教师 SHA 绑定；新入口只支持 online 冻结 VAR 教师')
        if not t.variance_checkpoint:
            raise ValueError('ACO 训练必须提供严格 v3 VAR 教师检查点')
        path, checkpoint_sha = resolve_checkpoint_reference(t.variance_checkpoint)
        teacher = read_checkpoint(path.relative_to(PROJECT_ROOT))
        require_contract(teacher.get('state_contract'))
        if teacher.get('task') != 'variance' or teacher.get('tables') != self.train.tables:
            raise CheckpointError('教师任务或完整 ID 表不同')
        saved_config = teacher.get('config')
        if not isinstance(saved_config, dict) or saved_config.get('schema_version') != 3:
            raise CheckpointError('教师缺少 schema3 完整配置')
        if (saved_config.get('task') != 'variance' or
                saved_config.get('training', {}).get('dataset_stage') != t.dataset_stage):
            raise CheckpointError('VAR 教师与 ACO 的 dataset_stage 必须相同')
        import hashlib
        digest = hashlib.sha256(json.dumps(saved_config, sort_keys=True, ensure_ascii=False,
                                          allow_nan=False).encode('utf-8')).hexdigest()
        if teacher.get('config_hash') != digest:
            raise CheckpointError('教师根 config_hash 与保存配置不符')
        if self.engineering:
            teacher_config = deepcopy(self.config)
            teacher_config.task = 'variance'
            teacher_config.model = ModelConfig(**saved_config['model'])
            teacher_config.audio = deepcopy(saved_config['audio'])
        else:
            teacher_config = config_from_dict(saved_config)
            accepted = path.parent / 'accepted.json'
            if not accepted.is_file():
                raise CheckpointError('VAR 教师缺少 accepted.json 验收记录')
            approval = json.loads(accepted.read_text(encoding='utf-8'))
            if approval.get('accepted') is not True or approval.get('sha256') != checkpoint_sha:
                raise CheckpointError('VAR 验收记录没有绑定当前权重 SHA')
        if teacher_config.audio != self.config.audio:
            raise CheckpointError('教师与 ACO 的音频网格不同')
        self.teacher = _build(teacher_config, self.train.tables).to(self.teacher_device).eval().requires_grad_(False)
        weights = teacher.get('ema')
        if not isinstance(weights, dict):
            raise CheckpointError('教师缺少 EMA，禁止静默改用 raw 权重')
        self._validate_weights(weights, self.teacher.state_dict(), 'teacher EMA')
        self.teacher.load_state_dict(weights, strict=True)
        self.teacher_identity = {'sha256': checkpoint_sha, 'config_hash': digest,
            'path': path.relative_to(PROJECT_ROOT).as_posix(), 'dataset_stage': t.dataset_stage,
            'tables_hash': stable_hash(teacher['tables']), 'weights': 'ema'}

    def autocast(self, device=None):
        device = self.device if device is None else torch.device(device)
        return torch.autocast(device.type, dtype=torch.bfloat16,
                              enabled=self.config.training.precision == 'bf16')

    def condition(self, batch, *, validation=False):
        if self.teacher is None:
            return batch
        t = self.config.training
        ratio = 1. if self.step < t.teacher_hold_steps else max(t.teacher_min_ratio,
            1. - (self.step - t.teacher_hold_steps) / t.teacher_decay_steps)
        generator = torch.Generator().manual_seed(t.seed + 7919 * self.microbatch + self.rank)
        use_gt = torch.rand((batch['frame_mask'].shape[0],), generator=generator) < ratio
        if validation:
            use_gt.zero_()  # 验证使用可部署教师条件，不借真实标签美化效果。
        # 未知 GT 逐轴使用冻结教师；不把质量为零的中性占位当真值。
        with torch.no_grad():
            prediction = self.teacher(_to(batch, self.teacher_device))
        device = batch['frame_mask'].device
        use_gt = use_gt.to(device)[:, None]
        physical = torch.where(use_gt[..., None] & (batch['state_weight'] > 0),
            batch['state_target'], prediction['state'].to(device))
        f0_mask = batch.get('f0_mask', batch['state_weight'][..., 0] > 0)
        f0 = torch.where(use_gt & f0_mask, batch['f0'], prediction['f0'].to(device))
        voiced = torch.where(use_gt & (batch['state_weight'][..., 4] > 0),
            batch['voiced'], prediction['voiced'].to(device))
        return {**batch, 'condition_f0': f0, 'condition_voiced': voiced, 'condition_state': physical}

    def _objectives(self, model, output, batch, *, vocoder=None):
        if self.config.task == 'acoustic':
            # 音频未支持的尾帧不能进入 Flow 或波形目标；谱面条件本身仍完整保留。
            visible = loss_frame_mask(batch) & batch.get('audio_frame_mask', batch['frame_mask'])
            target = torch.where(visible[..., None], batch['mel'], torch.zeros_like(batch['mel']))
            normalized = (target.float() - self.config.model.mel_mean) / self.config.model.mel_std
            output['flow_loss'] = model.flow.training_loss(normalized, output['coarse_normalized_mel'],
                output['flow_hidden'], output['code'], batch['frame_mask'], loss_mask=visible)
        terms = supervised_objectives(output, batch, self.config, self.step)
        if self.config.task == 'acoustic':
            wave = coupled_waveform_objectives(model, output, batch, self.config,
                self.vocoder if vocoder is None else vocoder, self.step, rank=self.rank, sample_sequence=self.microbatch)
            terms['total'] = terms['total'] + wave['total']
            terms.update({name: value for name, value in wave.items() if name != 'total'})
        return terms

    def loss(self, batch, *, validation=False):
        batch = self.condition(batch, validation=validation)
        terms = self.wrapped(batch)
        return terms, self.graph.last_output

    @staticmethod
    def _validate_weights(weights, expected, label):
        if not isinstance(weights, dict) or set(weights) != set(expected):
            raise CheckpointError(label + ' 参数键不完整')
        for name, target in expected.items():
            value = weights[name]
            if (not isinstance(value, torch.Tensor) or value.shape != target.shape or value.dtype != target.dtype
                    or value.layout != torch.strided or not torch.isfinite(value).all()):
                raise CheckpointError(label + ' 张量非法：' + name)
            if name.endswith('_chaosinger_contract_revision') and value.item() != 3:
                raise CheckpointError(label + ' 根契约 buffer 不是 revision3')

    def _schedule(self, step):
        return {'kind': 'v3.successful_update', 'completed_steps': step, 'next_update': step + 1,
                'next_learning_rate': learning_rate_for_update(self.config, step + 1)}

    def restore(self, path, *, payload=None):
        """先验证完整事务，再采用状态；绝不把残缺或仅权重文件当作严格恢复。"""
        if self.microbatch or self.step or any(p.grad is not None for p in self.model.parameters()):
            raise CheckpointError('恢复只允许在尚未训练的空事务上执行')
        if payload is None:
            payload = read_checkpoint(path)
        required = {'schema_version', 'interface', 'training_state_version', 'task', 'config',
            'config_hash', 'tables', 'state_contract', 'data_identity', 'source_identity', 'world_size',
            'step', 'microbatch', 'accumulation', 'schedule', 'model', 'optimizer', 'ema', 'ema_updates',
            'rank_states', 'teacher_identity', 'initialization'}
        if set(payload) != required or payload.get('training_state_version') != 3:
            raise CheckpointError('缺少完整 v3 训练状态或存在旧格式字段，禁止仅权重续训')
        require_contract(payload['state_contract'])
        if (payload['config'] != self.config.to_dict() or payload['config_hash'] != config_fingerprint(self.config)
                or payload['task'] != self.config.task):
            raise CheckpointError('严格恢复配置或根 config_hash 不符')
        for key, expected in (('data_identity', self.data_identity), ('source_identity', self.code_identity),
            ('tables', self.train.tables), ('world_size', self.world_size),
            ('teacher_identity', self.teacher_identity), ('accumulation', self.config.training.accumulate_grad_batches)):
            if payload[key] != expected:
                raise CheckpointError('严格恢复身份不符：' + key)
        step, microbatch = payload['step'], payload['microbatch']
        if (step > self.config.training.max_steps or type(microbatch) is not int
                or type(payload['accumulation']) is not int or microbatch != step * payload['accumulation']
                or type(payload['ema_updates']) is not int or payload['ema_updates'] != step
                or payload['schedule'] != self._schedule(step)):
            raise CheckpointError('更新/累积/EMA/LR 时钟不一致')
        self._validate_weights(payload['model'], self.model.state_dict(), 'raw')
        self._validate_weights(payload['ema'], self.model.state_dict(), 'EMA')
        states = payload['rank_states']
        if not isinstance(states, list) or len(states) != self.world_size:
            raise CheckpointError('rank 状态数量不同')
        for rank, state in enumerate(states):
            if not isinstance(state, dict) or set(state) != {'rank', 'sampler', 'rng'} or state['rank'] != rank:
                raise CheckpointError('rank 状态字段或次序非法')
            sampler = FrameBatchSampler(self.train.budget_lengths, self.sampler.max_frames, self.sampler.max_size,
                self.sampler.seed, rank=rank, world_size=self.world_size, epoch_indices=True)
            try:
                sampler.load_state_dict(state['sampler'])
            except ValueError as error:
                raise CheckpointError('采样器状态非法') from error
            if sampler.consumed_batches != microbatch:
                raise CheckpointError('采样消费量与已提交反向数不同')
            _validate_rng(state['rng'], self.device)
        # 正确顺序为 saved, optimizer, 具名可训练参数, step；临时优化器隔离失败加载。
        candidate = build_optimizer(self.model, self.config)
        validate_optimizer_state(payload['optimizer'], candidate,
            [(name, parameter) for name, parameter in self.model.named_parameters() if parameter.requires_grad], step)
        if step:
            lr = learning_rate_for_update(self.config, step)
            groups = [*candidate.param_groups]
            for child in getattr(candidate, 'optimizers', []):
                groups.extend(child.param_groups)
            if any(group['lr'] != lr for group in groups):
                raise CheckpointError('优化器保存 LR 与最后成功更新不同')
        initialization = payload['initialization']
        if self.config.training.dataset_stage == 'finetune':
            if (not isinstance(initialization, dict) or initialization.get('schema_version') != 3
                    or initialization.get('kind') != 'pretrain_to_finetune'
                    or initialization.get('target_tables_hash') != stable_hash(self.train.tables)
                    or initialization.get('source') != self.config.training.init_checkpoint
                    or initialization.get('weights') != ('ema' if self.config.training.init_use_ema else 'model')):
                raise CheckpointError('精调初始化审计状态缺失或不同')
        elif initialization is not None:
            raise CheckpointError('预训练不允许混入跨阶段初始化状态')
        self.initialization = deepcopy(initialization)
        self.model.load_state_dict(payload['model'], strict=True)
        self.optimizer = candidate
        self.ema = cpu_tree(payload['ema'])
        self.step, self.microbatch, self.ema_updates = step, microbatch, step
        self.last_saved_step = step
        self.sampler.load_state_dict(states[self.rank]['sampler'])
        self.train.set_epoch(self.sampler.epoch)
        _restore_rng(states[self.rank]['rng'], self.device)

    def save(self):
        error = None
        try:
            self._assert_output_binding()
            accumulation = self.config.training.accumulate_grad_batches
            if (self.microbatch != self.step * accumulation or self.ema_updates != self.step
                    or self.sampler.consumed_batches != self.microbatch
                    or any(parameter.grad is not None for parameter in self.model.parameters())):
                raise CheckpointError('禁止在未提交的梯度累积中保存：否则会丢失梯度')
            local = {'rank': self.rank, 'sampler': self.sampler.state_dict(), 'rng': _capture_rng(self.device)}
        except BaseException as caught:
            error = caught
        self._agree(error, '保存前事务检查')
        states = [None] * self.world_size
        if self.distributed:
            torch.distributed.all_gather_object(states, cpu_tree(local))
        else:
            states[0] = local
        error, result = None, None
        if self.rank == 0:
            try:
                result = self.manager.save({'schema_version': 3, 'interface': 'chaosinger.v3.checkpoint.v1',
                    'training_state_version': 3, 'task': self.config.task, 'config': self.config.to_dict(),
                    'config_hash': config_fingerprint(self.config), 'tables': self.train.tables,
                    'state_contract': contract(), 'data_identity': self.data_identity,
                    'source_identity': self.code_identity, 'world_size': self.world_size,
                    'step': self.step, 'microbatch': self.microbatch, 'accumulation': accumulation,
                    'schedule': self._schedule(self.step), 'model': self.model.state_dict(),
                    'optimizer': self.optimizer.state_dict(), 'ema': self.ema, 'ema_updates': self.ema_updates,
                    'rank_states': states, 'teacher_identity': self.teacher_identity,
                    'initialization': self.initialization})
            except BaseException as caught:
                error = caught
        self._agree(error, '原子提交检查点')
        self.last_saved_step = self.step
        return result

    def _preview(self, model, vocoder, output, batch, index):
        """同一真实中心窗的 GT/八步 Flow/粗 Mel，显式相同噪声及统一 Mel 色阶。"""
        t = self.config.training
        if (self.monitor is None or self.config.task != 'acoustic' or not t.val_with_vocoder
                or index >= t.num_valid_plots or self.step % t.tensorboard_media_interval):
            return
        visible = loss_frame_mask(batch) & batch.get('audio_frame_mask', batch['frame_mask'])
        i, start, end = choose_window(visible, self.config, self.step, rank=self.rank, sample_sequence=self.microbatch)
        frames = int(torch.nonzero(batch['frame_mask'][i], as_tuple=False)[-1, 0]) + 1
        a, b = window_context(visible[i], start, end)
        generator = torch.Generator(device=output['mel'].device).manual_seed(
            t.seed + 1009 * self.step + self.rank)
        coarse = output['coarse_normalized_mel'][i:i+1, :frames]
        noise = torch.randn(coarse.shape, device=coarse.device, dtype=coarse.dtype, generator=generator)
        endpoint = model.flow.endpoint(coarse, output['flow_hidden'][i:i+1, :frames],
            output['code'][i:i+1, :frames], batch['frame_mask'][i:i+1, :frames], noise, steps=8)
        endpoint = endpoint.float() * self.config.model.mel_std + self.config.model.mel_mean
        source_noise = torch.randn((1, 1, (b-a) * vocoder.generator.upp),
            device=coarse.device, generator=generator)
        hop = self.config.audio['hop_size']
        def render(mel):
            with torch.autocast(device_type=coarse.device.type, enabled=False):
                wave = render_acoustic_waveform(vocoder, model.wave_source,
                    output['source_filter'][i:i+1, a:b].float(), mel[:, a:b].float(),
                    output['f0'][i:i+1, a:b].float(), output['voiced'][i:i+1, a:b],
                    visible[i:i+1, a:b], source_noise)
            return wave[:, (start-a)*hop:(end-a)*hop]
        refined, auxiliary = render(endpoint), render(output['coarse_mel'][i:i+1, :frames])
        gt = batch['waveform'][i:i+1, start*hop:end*hop]
        mels = [batch['mel'][i, start:end].float(), endpoint[0, start:end],
                output['coarse_mel'][i, start:end].float()]
        low, high = mels[0].min(), mels[0].max()
        image = torch.cat(mels, 0).T.unsqueeze(0)
        image = ((image - low) / (high - low).clamp_min(1e-6)).clamp(0, 1).cpu()
        self.monitor.preview(index, self.step, gt=gt.cpu(), diff=refined.cpu(), aux=auxiliary.cpu(),
                             sample_rate=self.config.audio['sample_rate'], image=image)

    def validate(self):
        """只有 rank0 计算，但逐样本同步结果/异常；全部 rank 均不调用 DDP forward。"""
        rng = _capture_rng(self.device)
        old_threads = torch.get_num_threads()
        raw = evaluation = vocoder = None
        was_training = self.model.training
        result = None
        try:
            error = None
            if self.rank == 0:
                try:
                    if self.validation_device.type == 'cpu':
                        torch.set_num_threads(self.config.training.validation_cpu_threads)
                    if self.validation_device == self.device:
                        raw = cpu_tree(self.model.state_dict())
                        self.model.load_state_dict(self.ema, strict=True)
                        evaluation = self.model.eval()
                        vocoder = self.vocoder
                    else:
                        evaluation = _build(self.config, self.train.tables).to(self.validation_device).eval()
                        evaluation.load_state_dict(self.ema, strict=True)
                        if self.vocoder is not None:
                            vocoder = FrozenVocoder(project_path(self.config.vocoder_checkpoint)).to(self.validation_device)
                except BaseException as caught:
                    error = caught
            self._agree(error, 'EMA 验证初始化')
            sums = {}
            for index in range(len(self.valid)):
                error = None
                if self.rank == 0:
                    try:
                        batch = _to(collate_v3([self.valid[index]]), self.validation_device)
                        batch = self.condition(batch, validation=True)
                        with torch.no_grad(), self.autocast(self.validation_device):
                            output = evaluation(batch)
                            terms = self._objectives(evaluation, output, batch, vocoder=vocoder)
                            self._preview(evaluation, vocoder, output, batch, index)
                        for name, value in terms.items():
                            scalar = float(value)
                            if not np.isfinite(scalar):
                                raise FloatingPointError('验证目标非有限：' + name)
                            sums[name] = sums.get(name, 0.) + scalar
                    except BaseException as caught:
                        error = caught
                # 逐项传播读缓存、目标或媒体异常，避免其它 rank 永久等 barrier。
                self._agree(error, f'验证样本 {index}')
            error = None
            if self.rank == 0:
                try:
                    means = {name: value / len(self.valid) for name, value in sums.items()}
                    if self.monitor:
                        self.monitor.scalars('valid', means, self.step)
                    result = {'schema_version': 3, 'step': self.step, 'samples': len(self.valid),
                        'losses': means, 'weights': 'ema', 'device': str(self.validation_device)}
                    atomic_json(self.output / 'validation_latest.json', result)
                except BaseException as caught:
                    error = caught
            self._agree(error, '验证结果提交')
            return result
        finally:
            if raw is not None:
                self.model.load_state_dict(raw, strict=True)
            self.model.train(was_training)
            torch.set_num_threads(old_threads)
            _restore_rng(rng, self.device)

    def _loader(self):
        t = self.config.training
        # sampler 将 (epoch,index) 发给 worker；此处仅同步直接访问数据集的调试视图。
        self.train.set_epoch(self.sampler.epoch)
        # iterator 创建与 worker base_seed 使用独立流，恢复中途 epoch 不改变 dropout。
        generator = torch.Generator().manual_seed(t.seed + self.rank + 1000003 * self.sampler.epoch)
        return DataLoader(self.train, batch_sampler=self.sampler, collate_fn=collate_v3,
            num_workers=t.num_workers, pin_memory=t.pin_memory and self.device.type == 'cuda',
            generator=generator, **({'prefetch_factor': t.prefetch_factor,
                'persistent_workers': False} if t.num_workers else {}))

    def run(self, *, steps=None):
        t = self.config.training
        if steps is not None and (type(steps) is not int or steps < 0):
            self.close()
            raise ValueError('steps 必须为非负整数')
        end = t.max_steps if steps is None else min(t.max_steps, self.step + steps)
        self.model.train()
        try:
            while self.step < end:
                if not len(self.sampler):
                    self.sampler.next_epoch()
                iterator = iter(self._loader())
                # 不在 epoch 边界 zero_grad，跨 epoch 的未提交累积梯度必须继续保留。
                for unused in range(len(self.sampler)):
                    error = None
                    try:
                        batch = _to(next(iterator), self.device)
                    except BaseException as caught:
                        error = caught
                    self._agree(error, '读取训练批次')
                    last = (self.microbatch + 1) % t.accumulate_grad_batches == 0
                    context = self.wrapped.no_sync() if self.distributed and not last else nullcontext()
                    with context:
                        error = None
                        try:
                            with self.autocast():
                                terms, output = self.loss(batch)
                                loss = terms['total'] / t.accumulate_grad_batches
                            if not torch.isfinite(loss):
                                raise FloatingPointError('非有限 loss，拒绝提交采样游标')
                        except BaseException as caught:
                            error = caught
                        self._agree(error, '完整训练目标')
                        loss.backward()
                    self.microbatch += 1
                    self.sampler.commit()
                    if not last:
                        continue
                    error = None
                    try:
                        norm = nn.utils.clip_grad_norm_(self.model.parameters(), t.grad_clip, error_if_nonfinite=True)
                    except BaseException as caught:
                        error = caught
                    self._agree(error, '梯度有限性')
                    lr = learning_rate_for_update(self.config, self.step + 1)
                    for group in self.optimizer.param_groups:
                        group['lr'] = lr
                    error = None
                    try:
                        self.optimizer.step()
                    except BaseException as caught:
                        error = caught
                    self._agree(error, '优化器实际更新')
                    self.optimizer.zero_grad(set_to_none=True)
                    # 只有实际 optimizer.step 成功才推进调度、EMA 和保存/验证时钟。
                    self.step += 1
                    self.ema_updates += 1
                    with torch.no_grad():
                        for name, value in self.model.state_dict().items():
                            if value.is_floating_point():
                                self.ema[name].lerp_(value.detach().cpu(), 1. - t.ema_decay)
                            else:
                                self.ema[name].copy_(value.detach().cpu())
                    self.graph.last_output = None
                    if self.rank == 0 and self.step % t.log_every == 0:
                        print(json.dumps({'step': self.step, 'lr': lr, 'grad_norm': float(norm),
                            'loss': float(terms['total'].detach())}, ensure_ascii=False), flush=True)
                        if self.monitor:
                            self.monitor.scalars('train', {name: value.detach() for name, value in terms.items()}, self.step)
                            self.writer.add_scalar('train/lr', lr, self.step)
                            self.writer.add_scalar('train/grad_norm', float(norm), self.step)
                    if self.step % t.save_every == 0:
                        self.save()
                    if self.step % t.validate_every == 0:
                        self.validate()
                    if self.step >= end:
                        break
                del iterator
            # 终点恰好命中周期保存时不重复写第二份大检查点/永久点。
            if self.last_saved_step != self.step:
                self.save()
            return {'schema_version': 3, 'step': self.step, 'task': self.config.task,
                    'microbatch': self.microbatch, 'engineering': self.engineering,
                    'dataset_stage': t.dataset_stage}
        finally:
            self.close()

    def close(self):
        """构造中途失败同样释放锁/自有 DDP；每项清理独立尝试，不覆盖原异常。"""
        if self.closed:
            return
        self.closed = True
        actions = []
        if self.monitor is not None:
            actions.append(self.monitor.close)
        if self.lock is not None and self.lock.is_locked:
            actions.append(self.lock.release)
        if self.owns_group and torch.distributed.is_initialized():
            actions.append(torch.distributed.destroy_process_group)
        actions.append(lambda: torch.set_num_threads(self.old_threads))
        self.cleanup_errors = []
        for action in actions:
            try:
                action()
            except BaseException as error:
                self.cleanup_errors.append(str(error))


def run_training(config, resume=None, *, manifest=None, engineering=False, steps=None,
                 stage=None, init_checkpoint=None, use_ema=None, target_speakers=None,
                 resume_explicit_fields=(), **kwargs):
    """正式 CLI 与预检使用的稳定入口；旧 restart/repair 参数明确拒绝。"""
    if kwargs:
        raise ValueError('不支持旧训练入口参数：' + ','.join(sorted(kwargs)))
    if resume is not None and init_checkpoint is not None:
        raise ValueError('同阶段 resume 与跨阶段 init_checkpoint 不能同时指定')
    explicit = set(resume_explicit_fields)
    for name, value in (('dataset_stage', stage), ('init_checkpoint', init_checkpoint),
                        ('init_use_ema', use_ema), ('target_speakers', target_speakers)):
        if value is not None:explicit.add(name)
    if stage is not None or init_checkpoint is not None or use_ema is not None or target_speakers is not None:
        configure_stage(config, stage or config.training.dataset_stage, init_checkpoint=init_checkpoint,
                        use_ema=config.training.init_use_ema if use_ema is None else use_ema, target_speakers=target_speakers)
    manifest = manifest or (Path(config.training.prepared_dir) / 'manifest.json').as_posix()
    return Trainer(config, manifest, resume=resume, engineering=engineering,
                   resume_explicit_fields=explicit).run(steps=steps)
