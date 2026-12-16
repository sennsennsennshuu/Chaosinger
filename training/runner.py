"""严格 schema3 正式训练入口及可逐值恢复的更新事务。

模型、优化器、EMA、随机数与整句采样游标共同提交；只有完成的更新才推进
调度。数据读取、教师条件与同步验证明确传播错误，不复用旧控制或迁移执行器。
"""
from __future__ import annotations

from contextlib import nullcontext
from copy import deepcopy
from datetime import timedelta
from functools import cached_property
import json
import os
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from filelock import FileLock

from basics.cache_layout import cache_manifest_path
from basics.config import (PROJECT_ROOT, ModelConfig, artifact_path, training_path,
                           config_fingerprint, config_from_dict, project_path)
from basics.contract import contract, require_contract
from basics.phonemes import vocabulary_size
from modules.neural.split import VarianceSinger, AcousticSinger
from modules.neural.acoustic_waveform import FrozenVocoder, render_acoustic_waveform
from training.v3_data import V3Dataset, FrameBatchSampler, collate_v3
from training.physical_objective import supervised_objectives
from training.physical_validation import load_validation_acoustic, validation_physical_metrics
from training.waveform_training import choose_validation_windows
from training.aco_quality import add_structure, aligned_condition
from training.context import loss_frame_mask
from training.waveform_training import coupled_waveform_objectives, choose_window, audio_visible_mask, window_context
from training.transfer import (configure_stage, stage_window, prepared_dir_for_stage, resolve_resume_provenance,
                               dataset_switch, final_stage, initialize_transfer)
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
    names += [PROJECT_ROOT / name for name in ('training/runner.py', 'training/v3_data.py', 'training/duration_score.py',
        'training/physical_objective.py', 'training/context.py', 'training/transfer.py', 'training/optimizers.py', 'training/waveform_training.py',
        'training/waveform_losses.py', 'training/aco_quality.py', 'training/physical_validation.py', 'training/physical_metrics.py',
        'utils/checkpoint.py')]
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

    def forward(self, batch, *, validation=False):
        error = None
        try:
            output = getattr(self.owner, '_model_forward', self.model.forward)(batch)
        except Exception as caught:
            error = caught
        # 先同步前向错误，避免其它 rank 进入 coupled collective 后无限等待。
        self.owner._agree(error, '模型训练前向')
        self.last_output = output
        return self.owner._objectives(self.model, output, batch, validation=validation)


def _resolve_training_inputs(config, manifest, resume, *, explicit_fields, manifest_is_default):
    """验签并确定本次使用的断点、配置和特征索引，不构建模型或打开训练数据。"""
    training = config.training
    initial_stage = training.dataset_stage
    resume, payload = resolve_resume_provenance(config, resume, explicit_fields=explicit_fields)
    # 省略 --stage 时，已验签断点可能把默认预训练改为精调。只重选自动
    # 推导的索引，显式 --manifest 和直接传入 Trainer 的夹具始终由调用方决定。
    if manifest_is_default and training.dataset_stage != initial_stage:
        manifest = cache_manifest_path(training.prepared_dir, training.dataset_stage).as_posix()
    return resume, payload, manifest


class Trainer:
    def __init__(self, config, manifest, *, resume=None, engineering=False, feature_reader=None,
                 resume_explicit_fields=(), manifest_is_default=False):
        self.lock = self.monitor = self.writer = None
        self.owns_group = False
        self.closed = False
        self.old_threads = torch.get_num_threads()
        self.old_matmul_precision = None
        self.train_loader = None
        self.config, self.engineering = config, engineering
        try:
            self._initialize(config, manifest, resume, feature_reader, resume_explicit_fields,
                             manifest_is_default)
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
        effective = training_path(self.config.training.output_dir)
        if effective != self.output:
            raise CheckpointError('有效输出目录与已绑定的运行目录不一致')
        expected_lock = self.output / f'.rank{self.rank}.train.lock'
        if (self.lock is None or not self.lock.is_locked
                or Path(self.lock.lock_file).resolve() != expected_lock.resolve()):
            raise CheckpointError('输出目录没有匹配的当前 rank 独占锁')
        manager = getattr(self, 'manager', None)
        if manager is not None and manager.output_dir.resolve() != self.output:
            raise CheckpointError('检查点管理器与已锁定输出目录不一致')

    def _initialize(self, config, manifest, resume, feature_reader, resume_explicit_fields,
                    manifest_is_default):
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
            # 默认仍为单句；显式多句预算由采样器按当前可用条数安全裁剪。
            for name in ('waveform_samples', 'flow_endpoint_samples'):
                if type(getattr(t, name)) is not int or getattr(t, name) < 1:
                    raise ValueError(name + ' 必须为正整数')
            if t.precision not in ('bf16', 'fp32'):
                raise ValueError('新 v3 入口只支持 bf16/fp32；未实现 FP16 GradScaler')
            if type(t.devices) is int and t.devices != self.world_size:
                raise ValueError('training.devices 与实际 WORLD_SIZE 不一致，请使用 torchrun 启动多卡')
            # 来源/阶段只在绑定运行目录前解析一次；此后禁止改变输出目标。
            resume, resume_payload, manifest = _resolve_training_inputs(
                config, manifest, resume, explicit_fields=resume_explicit_fields,
                manifest_is_default=manifest_is_default)
            # 等恢复来源补齐后再确定分界，避免省略 --stage 时把精调当成预训练。
            _ = self.window
            self.validation_device = self._device(t.validation_device)
            self.teacher_device = self._device(t.teacher_device)
            self.ema_device = self._device(t.ema_device)
            if self.device.type == 'cuda':
                self.old_matmul_precision = torch.get_float32_matmul_precision()
                torch.set_float32_matmul_precision(t.float32_matmul_precision)
            if t.cpu_threads:
                torch.set_num_threads(t.cpu_threads)
            random.seed(t.seed + self.rank)
            np.random.seed((t.seed + self.rank) % 2**32)
            torch.manual_seed(t.seed + self.rank)
            self.output = training_path(t.output_dir)
            if not self.engineering and not self.output.is_relative_to(PROJECT_ROOT / 'work'):
                raise ValueError('正式训练的过程文件只能保存在 work 下')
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
                # 无累计分界的短工程任务保留独立权重迁移。正式交接必须等待优化器和教师就绪。
                if not self.window.stage_start:
                    self.initialization = initialize_transfer(self.model, t.init_checkpoint, tables=self.train.tables,
                        use_ema=t.init_use_ema, engineering=self.engineering)
            elif resume is None and t.init_checkpoint:
                raise CheckpointError('pretrain 不接受跨阶段初始化')
            self.optimizer = build_optimizer(self.model, config)
            self.sampler = FrameBatchSampler(self.train.budget_lengths, t.max_batch_frames, t.max_batch_size,
                t.seed, rank=self.rank, world_size=self.world_size, epoch_indices=True,
                weights=self.train.sampling_weights)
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
        self.ema = {name: value.detach().to(self.ema_device, copy=True)
                    for name, value in self.model.state_dict().items()}
        self._initialize_ema_groups()
        self.optimizer.zero_grad(set_to_none=True)
        error = None
        try:
            if resume is not None:
                self.restore(resume, payload=resume_payload)
            elif self.window.stage_start:
                self.restore(t.init_checkpoint, switch_dataset=True)
            restored_rng = _capture_rng(self.device)
            self._configure_training_execution()
            if t.tensorboard and self.rank == 0:
                from training.tensorboard import Monitor
                # 当前步已经成功提交；仅清掉断点之后的旧事件，不能误删当前步的图或训练损失。
                self.monitor = Monitor(self.output / 'tensorboard', purge_step=self.global_step + 1 if resume else None)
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

    def _initialize_ema_groups(self):
        """缓存同类型参数引用，不改变模型注册树；restore 替换 EMA 后重建。"""
        grouped, integers = {}, []
        for name, value in self.model.state_dict().items():
            target = self.ema[name]
            if value.is_floating_point():
                key = (target.device, target.dtype)
                targets, sources = grouped.setdefault(key, ([], []))
                targets.append(target)
                sources.append(value.detach())
            else:
                integers.append((target, value.detach()))
        self._ema_groups, self._ema_integers = tuple(grouped.values()), integers

    @torch.no_grad()
    def _update_ema(self):
        """每 K 次成功更新采样一次 EMA；中途保存不额外刷新，恢复时钟不漂移。

        decay**K 保持时间衰减尺度；K>1 是对模型轨迹的稀疏采样，并不声称
        与逐步读取不同参数的 EMA 数值相同。默认 K=1 保持原更新语义。
        """
        interval = self.config.training.ema_update_every
        if self.global_step % interval:
            return
        weight = 1. - self.config.training.ema_decay ** interval
        for targets, sources in self._ema_groups:
            values = [source.to(device=target.device, dtype=target.dtype)
                      for target, source in zip(targets, sources)]
            torch._foreach_lerp_(targets, values, weight)
        for target, source in self._ema_integers:
            target.copy_(source)
        self.ema_updates += 1

    def _configure_training_execution(self):
        """只编译训练 callable，模型、优化器和检查点始终使用原模块/原键。

        验证、原生推理与 ONNX 继续执行原图；Flow 的速度场在梯度积分内复用
        编译图，DDP 完整目标包装与 coupled 的错误传播不进入编译器。
        """
        self._model_forward = self.model.forward
        if not self.config.training.compile:
            return
        options = {'dynamic': True, 'mode': self.config.training.compile_mode}
        if hasattr(self.model, 'render_external'):
            # 随机增益计划、成对 RNG 重放与状态抖动留在 eager 编排层；
            # 只编译真正的 ACO 张量主干，不能因 Python 分支悄悄关闭增强。
            eager_core = self.model.render_external
            compiled_core = torch.compile(eager_core, **options)
            def render_external(*args, **kwargs):
                if self.model.training and torch.is_grad_enabled() and not torch.onnx.is_in_onnx_export():
                    return compiled_core(*args, **kwargs)
                return eager_core(*args, **kwargs)
            self.model.render_external = render_external
        else:
            self._model_forward = torch.compile(self.model.forward, **options)
        if hasattr(self.model, 'flow'):
            flow = self.model.flow
            eager = flow.velocity
            compiled = torch.compile(eager, **options)
            def velocity(*args, **kwargs):
                if flow.training and torch.is_grad_enabled() and not torch.onnx.is_in_onnx_export():
                    return compiled(*args, **kwargs)
                return eager(*args, **kwargs)
            flow.velocity = velocity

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
        # ACO 两个索引均读取同一份最终 VAR。单阶段小夹具仍使用自身阶段的教师。
        teacher_stage = final_stage(t)
        if (saved_config.get('task') != 'variance' or
                saved_config.get('training', {}).get('dataset_stage') != teacher_stage):
            raise CheckpointError('VAR 教师 dataset_stage 必须对应完整训练的最终阶段')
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
            if teacher.get('step') != t.max_steps:
                raise CheckpointError('VAR 教师不是完整训练的累计终点')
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
            'path': path.relative_to(PROJECT_ROOT).as_posix(), 'dataset_stage': teacher_stage,
            'tables_hash': stable_hash(teacher['tables']), 'weights': 'ema'}

    def autocast(self, device=None):
        device = self.device if device is None else torch.device(device)
        return torch.autocast(device.type, dtype=torch.bfloat16,
                              enabled=self.config.training.precision == 'bf16')

    def condition(self, batch, *, validation=False):
        if self.teacher is None:
            return batch
        t = self.config.training
        ratio = 1. if self.global_step < t.teacher_hold_steps else max(t.teacher_min_ratio,
            1. - (self.global_step - t.teacher_hold_steps) / t.teacher_decay_steps)
        generator = torch.Generator().manual_seed(t.seed + 7919 * self.microbatch + self.rank)
        draw = torch.rand((batch['frame_mask'].shape[0],), generator=generator)
        use_gt = draw < ratio
        # 共用同一随机数，不改变断点随机流和原有教师比例。教师句中一半保留
        # 完整预测，另一半仍用实测音高对齐谐波。验证只允许完整预测。
        align_rows = (draw < (1. + ratio) * .5) & (not validation)
        if validation:
            use_gt.zero_()  # 验证使用可部署教师条件，不借真实标签美化效果。
        device = batch['frame_mask'].device
        use_gt = use_gt.to(device)
        frame_mask = batch['frame_mask']
        known = batch['state_weight'] > 0
        if 'state_mask' in batch:
            known = known & batch['state_mask']
        f0_mask = batch.get('f0_mask', known[..., 0]) & known[..., 0]
        uv_mask = batch.get('voiced_mask', known[..., 4]) & known[..., 4]
        # 仅在每个可见帧的标签都有效时才允许跳过在线教师。其余整句先从
        # 预测出发，之后按轴补可信标签，未测音分及只读前窗不再使用占位值。
        supervised = audio_visible_mask(batch)
        missing = ~known.all(-1) | ~f0_mask | ~uv_mask | ~supervised
        selected = torch.nonzero((~use_gt) | (missing & frame_mask).any(1), as_tuple=False).flatten()
        physical, f0, voiced = batch['state_target'], batch['f0'], batch['voiced']
        if selected.numel():
            count = frame_mask.shape[0]
            # 张量与 UID 列表按同一索引裁批；元数据标量保持不变。
            subset = {name: (value.index_select(0, selected.to(value.device))
                if isinstance(value, torch.Tensor) and value.ndim and value.shape[0] == count
                else [value[i] for i in selected.tolist()] if isinstance(value, list) and len(value) == count
                else value) for name, value in batch.items()}
            with torch.no_grad():
                prediction = self.teacher(_to(subset, self.teacher_device))
            use = use_gt[selected, None]
            predicted = prediction['state'].to(device)
            take = use & supervised[selected]
            auxiliary = torch.where(take[..., None] & known[selected, :, 5:],
                                    physical[selected, :, 5:], predicted[..., 5:])
            state_part = torch.cat((predicted[..., :5], auxiliary), dim=-1)
            f0_part = prediction['f0'].to(device)
            voiced_part = prediction['voiced'].to(device)
            physical = physical.index_copy(0, selected, state_part)
            f0 = f0.index_copy(0, selected, f0_part)
            voiced = voiced.index_copy(0, selected, voiced_part)
        conditioned = {**batch, 'condition_f0': f0, 'condition_voiced': voiced, 'condition_state': physical}
        return aligned_condition(conditioned, stage=t.dataset_stage, validation=validation,
                                 align_rows=align_rows.to(device))

    def _objectives(self, model, output, batch, *, vocoder=None, validation=False):
        distributed = self.distributed and not validation
        error = None
        try:
            structure = self.config.task == 'acoustic' and not validation
            if self.config.task == 'acoustic':
                # 只读前窗仍参与积分，但无真实音频或非目标帧不进入监督。
                visible = audio_visible_mask(batch)
                target = torch.where(visible[..., None], batch['mel'], torch.zeros_like(batch['mel']))
                normalized = (target.float() - self.config.model.mel_mean) / self.config.model.mel_std
                flow = model.flow.training_loss(normalized, output['coarse_normalized_mel'],
                    output['flow_hidden'], output['code'], batch['frame_mask'], loss_mask=visible,
                    return_components=structure)
                output['flow_loss'] = flow['loss'] if structure else flow
            terms = supervised_objectives(output, batch, self.config, self.global_step)
            if structure:
                add_structure(terms, output['coarse_normalized_mel'], normalized, flow, batch, visible,
                              self.config, self.global_step)
                # 在波形和八步终点前向前释放不再需要的全分辨率参考速度。
                del flow
        except Exception as caught:
            error = caught
        if distributed:
            self._agree(error, '物理与Flow本地目标')
        elif error is not None:
            raise error
        if self.config.task == 'acoustic':
            wave = coupled_waveform_objectives(model, output, batch, self.config,
                self.vocoder if vocoder is None else vocoder, self.global_step, rank=self.rank,
                sample_sequence=self.microbatch, distributed=distributed, collect_endpoints=validation)
            terms['total'] = terms['total'] + wave['total']
            terms.update({name: value for name, value in wave.items() if name != 'total'})
        return terms

    def loss(self, batch, *, validation=False):
        batch = self.condition(batch, validation=validation)
        terms = self.wrapped(batch, validation=validation)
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

    @cached_property
    def window(self):
        """仅依赖已解析的训练配置；单独调用验证、恢复和预览时也能得到相同分界。"""
        return stage_window(self.config.training, engineering=getattr(self, 'engineering', False))

    @property
    def global_step(self):
        """公开的累计步：日志、TensorBoard、权重文件及索引全部使用同一条轴。
        self.step 只控制当前数据集的消费量和停止条件，其余训练逻辑一律使用累计步。
        """
        return self.window.stage_start + self.step

    def _schedule(self, step):
        return {'kind': 'v3.successful_update', 'completed_steps': step, 'next_update': step + 1,
                'next_learning_rate': learning_rate_for_update(self.config, step + 1)}

    def restore(self, path, *, payload=None, switch_dataset=False):
        """先验证完整事务，再采用状态；绝不把残缺或仅权重文件当作严格恢复。"""
        if self.microbatch or self.step or any(p.grad is not None for p in self.model.parameters()):
            raise CheckpointError('恢复只允许在尚未训练的空事务上执行')
        if switch_dataset:
            if payload is not None or path != self.config.training.init_checkpoint:
                raise CheckpointError('跨数据集必须读取配置中指定的父断点')
            source, digest = resolve_checkpoint_reference(path)
            payload = read_checkpoint(source.relative_to(PROJECT_ROOT))
            if Path(path).suffix == '.json':
                # 文件取自已验签的固定 PT；读完再确认提交指针没有移动或谎报步数。
                index = json.loads(project_path(path).read_bytes())
                if (index.get('step') != payload['step'] or index.get('checkpoint') != source.name
                        or index.get('sha256') != digest):
                    raise CheckpointError('换库父断点索引与实际 PT 不一致')
        elif payload is None:
            payload = read_checkpoint(path)
        required = {'schema_version', 'interface', 'training_state_version', 'task', 'config',
            'config_hash', 'tables', 'state_contract', 'data_identity', 'source_identity', 'world_size',
            'step', 'microbatch', 'accumulation', 'schedule', 'model', 'optimizer', 'ema', 'ema_updates',
            'rank_states', 'teacher_identity', 'initialization'}
        if set(payload) != required or payload.get('training_state_version') != 3:
            raise CheckpointError('缺少完整 v3 训练状态或存在旧格式字段，禁止仅权重续训')
        require_contract(payload['state_contract'])
        if switch_dataset:
            handoff = dataset_switch(self.config, payload, source, digest, self.window.stage_start)
        else:
            if (payload['config'] != self.config.to_dict() or payload['config_hash'] != config_fingerprint(self.config)
                    or payload['task'] != self.config.task):
                raise CheckpointError('严格恢复配置或根 config_hash 不符')
            if payload['data_identity'] != self.data_identity:
                raise CheckpointError('严格恢复身份不符：data_identity')
        for key, expected in (('source_identity', self.code_identity),
            ('tables', self.train.tables), ('world_size', self.world_size),
            ('teacher_identity', self.teacher_identity), ('accumulation', self.config.training.accumulate_grad_batches)):
            if payload[key] != expected:
                raise CheckpointError('严格恢复身份不符：' + key)
        # 更新、EMA、微批和调度全部沿用累计时钟；只有数据游标以阶段起点为零。
        completed, microbatch = payload['step'], payload['microbatch']
        step = completed - self.window.stage_start
        consumed = (completed if switch_dataset else step) * self.config.training.accumulate_grad_batches
        if (type(completed) is not int or not 0 <= step <= self.window.stage_updates or type(microbatch) is not int
                or type(payload['accumulation']) is not int or microbatch != completed * payload['accumulation']
                or type(payload['ema_updates']) is not int
                or payload['ema_updates'] != completed // self.config.training.ema_update_every
                or payload['schedule'] != self._schedule(completed)):
            raise CheckpointError('更新/累积/EMA/LR 时钟不一致')
        self._validate_weights(payload['model'], self.model.state_dict(), 'raw')
        self._validate_weights(payload['ema'], self.model.state_dict(), 'EMA')
        states = payload['rank_states']
        if not isinstance(states, list) or len(states) != self.world_size:
            raise CheckpointError('rank 状态数量不同')
        for rank, state in enumerate(states):
            if not isinstance(state, dict) or set(state) != {'rank', 'sampler', 'rng'} or state['rank'] != rank:
                raise CheckpointError('rank 状态字段或次序非法')
            if not isinstance(state['sampler'], dict) or state['sampler'].get('consumed_batches') != consumed:
                raise CheckpointError('采样消费量与本阶段已提交反向数不同')
            if not switch_dataset:
                sampler = FrameBatchSampler(self.train.budget_lengths, self.sampler.max_frames, self.sampler.max_size,
                    self.sampler.seed, rank=rank, world_size=self.world_size, epoch_indices=True,
                    weights=self.sampler.weights)
                try:
                    sampler.load_state_dict(state['sampler'])
                except ValueError as error:
                    raise CheckpointError('采样器状态非法') from error
            _validate_rng(state['rng'], self.device)
        # 正确顺序为 saved, optimizer, 具名可训练参数, step；临时优化器隔离失败加载。
        candidate = build_optimizer(self.model, self.config)
        validate_optimizer_state(payload['optimizer'], candidate,
            [(name, parameter) for name, parameter in self.model.named_parameters() if parameter.requires_grad], completed)
        if completed:
            lr = learning_rate_for_update(self.config, completed)
            groups = [*candidate.param_groups]
            for child in getattr(candidate, 'optimizers', []):
                groups.extend(child.param_groups)
            if any(group['lr'] != lr for group in groups):
                raise CheckpointError('优化器保存 LR 与最后成功更新不同')
        initialization = handoff if switch_dataset else payload['initialization']
        if self.window.stage_start:
            if (not isinstance(initialization, dict) or initialization.get('schema_version') != 3
                    or initialization.get('kind') != 'dataset_switch' or initialization.get('weights') != 'model'
                    or initialization.get('source') != self.config.training.init_checkpoint
                    or initialization.get('source_step') != self.window.stage_start
                    or initialization.get('initial_global_step') != self.window.stage_start
                    or initialization.get('target_tables_hash') != stable_hash(self.train.tables)
                    or initialization.get('reset') != ['sampler']):
                raise CheckpointError('缺少完整的换库交接记录，禁止把旧重启时钟当作连续训练')
        elif self.config.training.dataset_stage == 'finetune':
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
        self.ema = {name: value.detach().to(self.ema_device, copy=True)
                    for name, value in payload['ema'].items()}
        self._initialize_ema_groups()
        self.step, self.microbatch, self.ema_updates = step, microbatch, payload['ema_updates']
        if not switch_dataset:
            self.last_saved_step = step
            self.sampler.load_state_dict(states[self.rank]['sampler'])
        self.train.set_epoch(self.sampler.epoch)
        _restore_rng(states[self.rank]['rng'], self.device)

    def save(self):
        error = None
        try:
            self._assert_output_binding()
            accumulation = self.config.training.accumulate_grad_batches
            if (self.microbatch != self.global_step * accumulation
                    or self.ema_updates != self.global_step // self.config.training.ema_update_every
                    or self.sampler.consumed_batches != self.step * accumulation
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
                    'step': self.global_step, 'microbatch': self.microbatch, 'accumulation': accumulation,
                    'schedule': self._schedule(self.global_step), 'model': self.model.state_dict(),
                    'optimizer': self.optimizer.state_dict(), 'ema': cpu_tree(self.ema), 'ema_updates': self.ema_updates,
                    'rank_states': states, 'teacher_identity': self.teacher_identity,
                    'initialization': self.initialization})
            except BaseException as caught:
                error = caught
        self._agree(error, '原子提交检查点')
        self.last_saved_step = self.step
        return result

    def _preview(self, model, vocoder, output, batch, index):
        """VAR 直接绘制单句预测，ACO 在同一个中心窗比较 GT、八步 Flow 和粗 Mel。"""
        t = self.config.training
        if self.monitor is None or index >= t.num_valid_plots or self.global_step % t.tensorboard_media_interval:
            return
        if self.config.task == 'variance':
            # VAR 不依赖声码器，无论是否配置了联动声学验证，都只写图像。
            from training.variance_previews import variance_plots
            for name, image in variance_plots(batch, output, self.config, self.valid.tables['vocabulary']):
                self.writer.add_image(f'preview/sample_{index:02d}/{name}', image, self.global_step, dataformats='HWC')
            return
        if self.config.task != 'acoustic' or not t.val_with_vocoder:
            return
        visible = loss_frame_mask(batch) & batch.get('audio_frame_mask', batch['frame_mask'])
        plan = choose_validation_windows(visible, self.config, self.global_step, samples=1, rank=self.rank,
            sample_sequence=self.microbatch, phrase_mask=loss_frame_mask(batch))
        if not plan:
            return
        i, start, end = plan[0]
        frames = int(torch.nonzero(batch['frame_mask'][i], as_tuple=False)[-1, 0]) + 1
        a, b = window_context(visible[i], start, end)
        generator = torch.Generator(device=output['mel'].device).manual_seed(
            t.seed + 1009 * self.global_step + self.rank)
        coarse = output['coarse_normalized_mel'][i:i+1, :frames]
        noise = torch.randn(coarse.shape, device=coarse.device, dtype=coarse.dtype, generator=generator)
        endpoint = model.flow.endpoint(coarse, output['flow_hidden'][i:i+1, :frames],
            output['code'][i:i+1, :frames], batch['frame_mask'][i:i+1, :frames], noise, steps=8)
        endpoint = endpoint.float() * self.config.model.mel_std + self.config.model.mel_mean
        source_noise = torch.randn((1, 1, (b-a) * vocoder.generator.upp),
            device=coarse.device, generator=generator)
        hop = self.config.audio['hop_size']
        # 预览与 H 整句物理看板使用同一整句声门时钟，不能在裁窗处重新积分。
        phase = vocoder.generator.source_phase(output['f0'][i:i+1].float())
        phase = phase[:, :, a * vocoder.generator.upp:b * vocoder.generator.upp]
        def render(mel):
            with torch.autocast(device_type=coarse.device.type, enabled=False):
                wave = render_acoustic_waveform(vocoder, model.wave_source,
                    output['source_filter'][i:i+1, a:b].float(), mel[:, a:b].float(),
                    output['f0'][i:i+1, a:b].float(), output['voiced'][i:i+1, a:b],
                    visible[i:i+1, a:b], source_noise, phase=phase)
            return wave[:, (start-a)*hop:(end-a)*hop]
        refined, auxiliary = render(endpoint), render(output['coarse_mel'][i:i+1, :frames])
        gt = batch['waveform'][i:i+1, start*hop:end*hop]
        mels = [batch['mel'][i, start:end].float(), endpoint[0, start:end],
                output['coarse_mel'][i, start:end].float()]
        low, high = mels[0].min(), mels[0].max()
        image = torch.cat(mels, 0).T.unsqueeze(0)
        image = ((image - low) / (high - low).clamp_min(1e-6)).clamp(0, 1).cpu()
        self.monitor.preview(index, self.global_step, gt=gt.cpu(), diff=refined.cpu(), aux=auxiliary.cpu(),
                             sample_rate=self.config.audio['sample_rate'], image=image)

    def validate(self):
        """只有 rank0 计算，但逐样本同步结果/异常；全部 rank 均不调用 DDP forward。"""
        rng = _capture_rng(self.device)
        old_threads = torch.get_num_threads()
        raw = evaluation = vocoder = acoustic = None
        physics, acoustic_identity = [], None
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
                    acoustic, acoustic_identity = load_validation_acoustic(self.config,
                        self.train.tables, self.validation_device, engineering=getattr(self, 'engineering', False))
                    if acoustic is not None:
                        vocoder = FrozenVocoder(project_path(acoustic.config.vocoder_checkpoint)).to(self.validation_device)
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
                            terms = self._objectives(evaluation, output, batch, vocoder=vocoder, validation=True)
                            self._preview(evaluation, vocoder, output, batch, index)
                            physics.append(validation_physical_metrics(evaluation, output, batch, self.config,
                                vocoder, acoustic=acoustic, step=self.global_step, sequence=self.microbatch))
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
                        self.monitor.scalars('valid', means, self.global_step)
                    from training.physical_metrics import (aggregate_physical_metrics,
                        aggregate_state_physical_metrics, metric_scalars)
                    physical = {
                        'waveform': aggregate_physical_metrics([entry['waveform'] for entry in physics]),
                        'state': aggregate_state_physical_metrics([entry['state'] for entry in physics]),
                        'prediction_waveform_available': self.config.task == 'acoustic' or acoustic is not None,
                        'validation_acoustic': acoustic_identity,
                        'scope': 'whole_target_phrase_gt_rms_quartiles; masked_context_and_audio_gaps_excluded'}
                    if self.monitor:
                        scalars = {kind + '/' + key: value for kind in ('waveform', 'state')
                            for key, value in metric_scalars(physical[kind]).items()}
                        self.monitor.physical_scalars(scalars, self.global_step)
                    result = {'schema_version': 3, 'step': self.global_step, 'samples': len(self.valid),
                        'losses': means, 'physical_metrics': physical,
                        'physical_samples': physics, 'weights': 'ema', 'device': str(self.validation_device)}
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
        # 数据集抽样由 (seed,epoch,index) 寻址；持久 worker 不依赖进程 RNG。
        self.train.set_epoch(self.sampler.epoch)
        if self.train_loader is None:
            # 独立 generator 隔离 iterator/worker 初始化，不消耗模型 Dropout 的随机流。
            generator = torch.Generator().manual_seed(t.seed + self.rank)
            self.train_loader = DataLoader(self.train, batch_sampler=self.sampler, collate_fn=collate_v3,
                num_workers=t.num_workers, pin_memory=t.pin_memory and self.device.type == 'cuda',
                generator=generator, **({'prefetch_factor': t.prefetch_factor,
                    'persistent_workers': True} if t.num_workers else {}))
        return self.train_loader

    def run(self, *, steps=None):
        t = self.config.training
        if steps is not None and (type(steps) is not int or steps < 0):
            self.close()
            raise ValueError('steps 必须为非负整数')
        end = self.window.stage_updates if steps is None else min(self.window.stage_updates, self.step + steps)
        self.model.train()
        try:
            # 周期保存早于验证，恰在此处中断时须补完验证，尤其不能直接发布未复评的终点。
            if (not self.engineering and self.step and self.last_saved_step == self.step
                    and (self.global_step % t.validate_every == 0 or self.step == self.window.stage_updates)):
                self.validate()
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
                    lr = learning_rate_for_update(self.config, self.global_step + 1)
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
                    self._update_ema()
                    self.graph.last_output = None
                    if self.rank == 0 and self.global_step % t.log_every == 0:
                        print(json.dumps({'step': self.global_step, 'lr': lr, 'grad_norm': float(norm),
                            'loss': float(terms['total'].detach())}, ensure_ascii=False), flush=True)
                        if self.monitor:
                            self.monitor.scalars('train', {name: value.detach() for name, value in terms.items()}, self.global_step)
                            self.writer.add_scalar('train/lr', lr, self.global_step)
                            self.writer.add_scalar('train/grad_norm', float(norm), self.global_step)
                    if self.global_step % t.save_every == 0:
                        self.save()
                    if (self.global_step % t.validate_every == 0
                            or (not self.engineering and self.step == self.window.stage_updates)):
                        self.validate()
                    if self.step >= end:
                        break
                del iterator
            # 终点恰好命中周期保存时不重复写第二份大检查点/永久点。
            if self.last_saved_step != self.step:
                self.save()
            # 短跑、工程夹具和中断恢复只生成过程断点。正式终点由主进程单独发布。
            if not self.engineering and self.global_step == self.window.stage_end:
                error = None
                if self.rank == 0:
                    try:
                        self.manager.publish_final(self.config.task, t.dataset_stage, self.global_step)
                    except BaseException as caught:
                        error = caught
                self._agree(error, '发布最终权重')
            return {'schema_version': 3, 'step': self.global_step, 'task': self.config.task,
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
        loader = getattr(self, 'train_loader', None)
        iterator = getattr(loader, '_iterator', None)
        if iterator is not None:
            actions.append(iterator._shutdown_workers)
        # 主进程的 reader 与 worker 的独立句柄分别释放；重复 close 必须安全。
        reader = getattr(getattr(self, 'train', None), 'reader', None)
        if callable(getattr(reader, 'close', None)):
            actions.append(reader.close)
        if self.old_matmul_precision is not None:
            actions.append(lambda: torch.set_float32_matmul_precision(self.old_matmul_precision))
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
    elif manifest is None:
        # Python 调用方可以不经过 CLI。只同步缓存目录，不重置自定义学习率或预热步数。
        config.training.prepared_dir = prepared_dir_for_stage(config, config.training.dataset_stage)
    manifest_is_default = manifest is None
    if manifest_is_default:
        manifest = cache_manifest_path(config.training.prepared_dir, config.training.dataset_stage).as_posix()
    return Trainer(config, manifest, resume=resume, engineering=engineering,
                   resume_explicit_fields=explicit, manifest_is_default=manifest_is_default).run(steps=steps)
