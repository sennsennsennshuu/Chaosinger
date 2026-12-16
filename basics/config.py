"""Chaosinger v3 严格配置、项目相对路径和可复现序列化。

配置加载只读取 YAML，不读取音频、不创建目录、不加载模型。schema 3 不迁移
旧配置；缺少版本、未知字段、重复键、继承环和同层别名碰撞均立即报错。
真实分析器提供 119 个观测槽，其中只有 117 个受监督，不能混为 117 维接口。
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any
import hashlib
import json
import math

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def project_path(value: str | Path, *, output: bool = False) -> Path:
    """解析项目相对路径；只读输入允许显式复用上级目录。

    同时识别 Windows 和 POSIX 的绝对路径，避免 Linux 将 C:\\foo 当作相对路径。
    output=True 保留原公开 API 的项目内边界；具体生成位置还须由 artifact_path
    限制在 artifacts，配置文件本身使用单独的 _configuration_path 检查。
    """
    if not isinstance(value, (str, Path)) or not str(value).strip():
        raise ValueError('项目配置路径必须为非空相对路径')
    text = str(value)
    windows, posix = PureWindowsPath(text), PurePosixPath(text)
    if windows.drive or windows.root or posix.is_absolute():
        raise ValueError(f'项目配置必须使用相对路径：{value}')
    resolved = (PROJECT_ROOT / Path(text.replace('\\', '/'))).resolve()
    if output and not resolved.is_relative_to(PROJECT_ROOT):
        raise ValueError(f'输出或配置文件不能离开项目目录：{value}')
    return resolved


def artifact_path(value: str | Path) -> Path:
    """生成物必须位于当前 v3/artifacts 内，含 .. 或符号链接时也检查真实目标。"""
    resolved = project_path(value, output=True)
    artifact_root = PROJECT_ROOT / 'artifacts'
    if not resolved.is_relative_to(artifact_root):
        raise ValueError(f'v3 产物只能写入 artifacts：{value}')
    return resolved


def training_path(value: str | Path) -> Path:
    """训练运行目录在 work；兼容工程夹具和只读的旧版权重路径。"""
    resolved = project_path(value, output=True)
    root = PROJECT_ROOT / 'work'
    if resolved != root and resolved.is_relative_to(root):
        return resolved
    return artifact_path(value)


def prepared_cache_path(value: str | Path, *, allow_base: bool = False) -> Path:
    """仅解析阶段特征缓存；不扩大全局 artifact_path 的生成物权限。

    旧缓存继续使用 artifacts 的独立子目录，新缓存仅允许 data/binary 下的
    pretrain、finetune 及其子目录。data/binary 本身只作为配置中的阶段基目录，
    写入器不得直接向该共享根发布 manifest。逐级检查未经 resolve 的路径，
    防止项目内部的链接别名绕过真实目标校验；Windows 路径规则在各平台一致。
    """
    resolved = project_path(value, output=True)
    relative = Path(str(value).replace('\\', '/'))
    parts = PurePosixPath(str(value).replace('\\', '/')).parts
    # 拒绝先穿越再返回、Windows 尾点/尾空格别名和 NTFS 备用数据流。
    if any(part == '..' or part != part.rstrip(' .') or ':' in part or '\0' in part
           for part in parts):
        raise ValueError(f'缓存路径不能含路径穿越或 Windows 路径别名：{value}')
    path = PROJECT_ROOT / relative
    artifact_root = PROJECT_ROOT / 'artifacts'
    binary_root = PROJECT_ROOT / 'data' / 'binary'
    in_artifacts = any(path != base and path.is_relative_to(base)
                       for base in (artifact_root, PROJECT_ROOT / 'work'))
    binary_parts = path.relative_to(binary_root).parts if path.is_relative_to(binary_root) else ()
    in_binary_stage = bool(binary_parts) and binary_parts[0] in ('pretrain', 'finetune')
    if not (in_artifacts or in_binary_stage or (allow_base and path == binary_root)):
        raise ValueError('特征缓存必须位于 work、旧 artifacts 独立子目录或 data/binary/<pretrain|finetune>')
    current = PROJECT_ROOT
    for part in path.relative_to(PROJECT_ROOT).parts:
        current = current / part
        if current.is_symlink() or current.is_junction():
            raise ValueError('缓存路径不能含符号链接或 junction')
    return resolved


def _configuration_path(value: str | Path) -> Path:
    """配置只从 v3 内部读取；禁止通过 base_config 混载 v2 模型配置。"""
    return project_path(value, output=True)


@dataclass
class ModelConfig:
    """唯一正式 768d 结构入口；小尺寸仅允许内部单元 fixture 显式构造。"""
    hidden_size: int = 768
    num_heads: int = 12
    encoder_layers: int = 8
    state_layers: int = 4
    phonator_layers: int = 12
    flow_layers: int = 8
    ffn_multiplier: int = 4
    kernel_size: int = 15
    dropout: float = .1
    drop_path_rate: float = .1
    state_stride: int = 4
    gradient_checkpointing: bool | str = True
    pitch_limit_cents: float = 1200.
    mel_mean: float = -5.
    mel_std: float = 3.
    flow_steps: int = 8
    reflow_t0: float = .4
    voicing_threshold: float = .45
    # v3 不保留旧版本回退开关；12 维微观头由模型及声码器合同共同约束。
    source_filter_revision: int = 3
    source_filter_residual_limit: float = .25


@dataclass
class LossConfig:
    """直接观测及波形目标；不包含无标签控制、旧状态锚和历史迁移版本。"""
    objective_version: int = 3
    mel: float = 1.
    duration: float = .05
    pitch: float = .2
    voicing: float = .1
    periodicity: float = .05
    onset: float = .1
    vibrato: float = .2
    dynamics: float = .1
    glottal: float = .05
    hf_energy: float = .05
    oral_projection: float = .1
    oral_polarity: float = .1
    oral_trajectory: float = .05
    # 仅约束固定构音下的录音增益干预，保留原始力度与音色的自然联系。
    oral_gain_decoupling: float = .05
    macro_envelope: float = .1
    macro_difference: float = .05
    flow: float = .5
    flow_start_step: int = 3000
    flow_warmup_steps: int = 6000
    # 终点指实际八步 Heun 输出；禁止用单次速度外推替代。
    flow_endpoint: float = .2
    flow_endpoint_start_step: int = 0
    flow_endpoint_warmup_steps: int = 6000
    waveform: float = .03
    waveform_stft: float = 1.
    waveform_macro: float = .1
    waveform_macro_difference: float = .05
    waveform_start_step: int = 0
    waveform_warmup_steps: int = 2000
    waveform_gradient_mode: str = 'coupled'
    inter_harmonic_valley: float = .05
    glottal_modulation: float = .05
    # H：逐窗相对 GT 监督，不增加状态维度或离散唱法分类头。
    lf_cycle_coherence: float = .05
    glottal_tilt: float = .03
    state_coupling_diff: float = .05
    glide_edge_weight: float = 1.5
    glide_edge_seconds: float = .15
    waveform_stft_sizes: list[int] = field(default_factory=lambda: [256, 512, 1024, 2048, 4096])
    harmonic_frequency_min_hz: float = 2000.
    harmonic_frequency_max_hz: float = 10000.


@dataclass
class TrainingConfig:
    """训练执行参数；LR 时钟与 max_steps 独立，过程目录位于 work。"""
    seed: int = 20261208
    device: str = 'cuda'
    precision: str = 'bf16'
    max_steps: int = 100000
    learning_rate: float = 8.e-5
    min_learning_rate: float = 0.
    warmup_steps: int = 4000
    lr_scheduler: str = 'warmup_step'
    lr_decay_steps: int = 5000
    lr_decay_gamma: float = .8
    lr_slow_start_steps: int = 20000
    lr_slow_start_reference_steps: int = 100000
    weight_decay: float = .01
    optimizer_cls: str = 'modules.optimizer.muon.Muon_AdamW'
    muon_args: dict[str, Any] = field(default_factory=lambda: {
        'weight_decay': .1, 'momentum': .95, 'nesterov': True, 'ns_steps': 5})
    adamw_args: dict[str, Any] = field(default_factory=lambda: {'weight_decay': 0.})
    grad_clip: float = 1.
    accumulate_grad_batches: int = 1
    max_batch_frames: int = 12000
    max_batch_size: int = 12
    num_workers: int = 0
    validate_every: int = 2000
    save_every: int = 1000
    log_every: int = 25
    keep_checkpoints: int = 5
    permanent_ckpt_start: int = 10000
    permanent_ckpt_interval: int = 10000
    tensorboard: bool = True
    tensorboard_media_interval: int = 4000
    num_valid_plots: int = 5
    val_with_vocoder: bool = True
    # 阶段与任务独立：同阶段完整恢复，pretrain→finetune 只继承权重。
    dataset_stage: str = 'pretrain'
    pretrain_learning_rate: float = 8.e-5
    pretrain_warmup_steps: int = 4000
    finetune_learning_rate: float = 3.e-5
    finetune_warmup_steps: int = 500
    init_checkpoint: str | None = None
    init_use_ema: bool = True
    target_speakers: list[str] = field(default_factory=list)
    # 冻结尚未实现，入口显式拒绝；不复用旧控制迁移逻辑。
    freezing_enabled: bool = False
    frozen_params: list[str] = field(default_factory=list)
    adaptive_resources: bool = False
    resource_interval: int = 50
    min_workers: int = 0
    max_workers: int = 8
    prefetch_factor: int = 2
    pin_memory: bool = True
    cpu_threads: int = 0
    resource_memory_fraction: float = .8
    gpu_memory_reserve_mb: int = 1024
    gpu_prefetch: bool = False
    devices: str | int = 'auto'
    distributed_backend: str = 'auto'
    ema_decay: float = .999
    # EMA 默认驻留训练设备；CPU 节省显存时可显式降低更新频率。
    ema_device: str = 'auto'
    ema_update_every: int = 1
    # once 以冻结缓存为前提；每个进程首次读块仍进行完整内容和结构验签。
    cache_verify_mode: str = 'once'
    compile: bool = False
    compile_mode: str = 'default'
    float32_matmul_precision: str = 'high'
    output_dir: str = 'work/checkpoints/variance'
    prepared_dir: str = 'artifacts/data'
    variance_checkpoint: str | None = None
    acoustic_condition_mode: str = 'online'
    acoustic_cache_filename: str = 'training_cache.data'
    # auto 随训练设备；cloud 使用 GPU 教师，local 可显式 CPU，权重始终冻结。
    teacher_device: str = 'auto'
    teacher_hold_steps: int = 2000
    teacher_decay_steps: int = 8000
    teacher_min_ratio: float = .2
    # 每步从批内抽取有效 0.5–1.0 s 窗口，不能退化为整批整句声码器反传。
    waveform_samples: int = 1
    waveform_min_seconds: float = .5
    waveform_max_seconds: float = 1.
    waveform_batch_size: int = 1
    waveform_batch_frames: int = 86
    flow_endpoint_samples: int = 1
    flow_endpoint_execution: str = 'direct_trimmed'
    async_validation: bool = False
    validation_device: str = 'cuda'
    validation_cpu_threads: int = 4
    # 每批 25% 概率附加一次有检查点的 ACO 增益反例；eval/导出不执行。
    oral_gain_probability: float = .25
    oral_gain_max_db: float = 3.

    # G：只在训练集拼接同歌手同音色前窗；所有监督由独立 loss mask 限定目标句。
    context_prob_zero: float = .25
    context_neighbor_prob: float = .70
    context_min_seconds: float = .5
    context_max_seconds: float = 4.
    context_neighbor_min_seconds: float = 2.
    context_sp_min_seconds: float = .15
    context_sp_max_seconds: float = .30
    # 编码状态只抖动5:32；主F0/清浊和全部监督目标绝不原位修改。
    aco_state_jitter_std_min: float = .01
    aco_state_jitter_std_max: float = .02
    # H：仅预训练可选补偿；每个原句最多追加一次，默认关闭。
    dynamic_range_oversample: bool = False
    dynamic_range_oversample_max: float = 2.
    # VAR 配套 ACO 可选验证链；缺权重时波形预测指标必须明确为缺测。
    validation_acoustic_checkpoint: str | None = None


@dataclass
class AnalysisConfig:
    """实际 metadata 为119槽/117受监督维度；RMVPE提供主F0，pitch.onnx提供辅助清浊与周期质量。"""
    analyzer_model: str = 'checkpoints/analyzer/analyzer.onnx'
    analyzer_metadata: str = 'checkpoints/analyzer/analyzer_metadata.json'
    pitch_model: str = 'checkpoints/analyzer/pitch.onnx'
    pitch_metadata: str = 'checkpoints/analyzer/pitch_metadata.json'
    observation_dim: int = 119
    supervised_observation_dim: int = 117
    filename: str = 'analysis.data'
    minimum_rms_dbfs: float = -65.
    periodicity_threshold: float = .7
    vr_checkpoint: str = 'checkpoints/vr/model.pt'
    vr_device: str = 'auto'
    min_observation_quality: float = .2
    neighbor_max_gap_seconds: float = 3.


@dataclass
class Config:
    """公开入口保留 Config.audio/model/loss/training 与完整 to_dict 序列化。"""
    schema_version: int = 3
    task: str = 'variance'
    analysis: AnalysisConfig = field(default_factory=AnalysisConfig)
    audio: dict[str, Any] = field(default_factory=lambda: {
        'sample_rate': 44100, 'hop_size': 512, 'n_fft': 2048, 'win_size': 2048,
        'num_mels': 128, 'fmin': 40., 'fmax': 16000.})
    model: ModelConfig = field(default_factory=ModelConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    data: dict[str, Any] = field(default_factory=lambda: {
        'max_phrase_seconds': 42., 'min_phrase_seconds': .25, 'validation_fraction': .05,
        'channel_policy': 'reject', 'alignment_tolerance_seconds': .05,
        'missing_score': 'reject', 'pitch_device': 'cpu', 'rest_voicing_policy': 'mask'})
    dataset_config: str = 'configs/dataset.yaml'
    vocoder_checkpoint: str = 'checkpoints/pc_nsf_hifigan_44.1k_hop512_128bin_2025.02/model.ckpt'
    pitch_checkpoint: str = 'checkpoints/rmvpe/model.pt'

    def to_dict(self) -> dict[str, Any]:
        """保存全部有效字段；不删除调度时钟、不携带继承指令或依赖默认版本。"""
        return asdict(self)


# 顶层简写只用于编辑便利；同文件出现简写与嵌套写法时始终拒绝碰撞。
TOP_LEVEL_FIELD_MAP: dict[str, tuple[str, ...]] = {
    'audio_sample_rate': ('audio', 'sample_rate'), 'audio_num_mel_bins': ('audio', 'num_mels'),
    'hop_size': ('audio', 'hop_size'), 'fft_size': ('audio', 'n_fft'), 'win_size': ('audio', 'win_size'),
    'fmin': ('audio', 'fmin'), 'fmax': ('audio', 'fmax'),
    **{name: ('model', name) for name in (
        'hidden_size', 'num_heads', 'encoder_layers', 'state_layers', 'phonator_layers',
        'flow_layers', 'ffn_multiplier', 'kernel_size', 'dropout', 'drop_path_rate',
        'state_stride', 'gradient_checkpointing', 'pitch_limit_cents', 'mel_mean', 'mel_std', 'flow_steps')},
    **{name: ('training', name) for name in (
        'seed', 'device', 'precision', 'min_learning_rate', 'warmup_steps', 'lr_scheduler',
        'lr_decay_steps', 'lr_decay_gamma', 'lr_slow_start_steps', 'lr_slow_start_reference_steps',
        'grad_clip', 'accumulate_grad_batches', 'max_batch_frames', 'max_batch_size', 'save_every',
        'log_every', 'permanent_ckpt_start', 'permanent_ckpt_interval', 'tensorboard',
        'tensorboard_media_interval', 'num_valid_plots', 'val_with_vocoder', 'dataset_stage',
        'pretrain_learning_rate', 'pretrain_warmup_steps', 'finetune_learning_rate',
        'finetune_warmup_steps', 'init_checkpoint', 'init_use_ema', 'target_speakers', 'teacher_device',
        'freezing_enabled', 'frozen_params', 'adaptive_resources', 'resource_interval', 'min_workers',
        'max_workers', 'prefetch_factor', 'pin_memory', 'cpu_threads', 'resource_memory_fraction',
        'gpu_memory_reserve_mb', 'gpu_prefetch', 'distributed_backend', 'ema_decay', 'ema_device', 'ema_update_every', 'cache_verify_mode', 'compile', 'compile_mode', 'float32_matmul_precision', 'output_dir')},
    'max_updates': ('training', 'max_steps'), 'ds_workers': ('training', 'num_workers'),
    'val_check_interval': ('training', 'validate_every'), 'num_ckpt_keep': ('training', 'keep_checkpoints'),
    'pl_trainer_devices': ('training', 'devices'), 'binary_data_dir': ('training', 'prepared_dir'),
    'vocoder_ckpt': ('vocoder_checkpoint',), 'pe_ckpt': ('pitch_checkpoint',),
}
OPTIMIZER_FIELD_MAP = {name: ('training', target) for name, target in (
    ('lr', 'learning_rate'), ('weight_decay', 'weight_decay'), ('optimizer_cls', 'optimizer_cls'),
    ('muon_args', 'muon_args'), ('adamw_args', 'adamw_args'))}
_SECTION_CLASSES = {'model': ModelConfig, 'loss': LossConfig, 'training': TrainingConfig, 'analysis': AnalysisConfig}
_SECTION_FIELDS = {name: {spec.name for spec in fields(cls)} for name, cls in _SECTION_CLASSES.items()}
_SECTION_FIELDS.update(audio=set(Config().audio), data=set(Config().data))


def _mapping(value: Any, label: str) -> dict[str, Any]:
    """不接受 None、序列或非字符串键，避免 YAML 错误静默落入默认配置。"""
    if not isinstance(value, dict) or any(not isinstance(key, str) for key in value):
        raise ValueError(f'{label} 必须是字符串键的配置映射')
    return value


def _known_keys(values: dict[str, Any], allowed: set[str], label: str) -> None:
    unknown = set(values) - allowed
    if unknown:
        raise ValueError(f'{label} 存在未知配置项：{sorted(unknown)}')


def _validate_tree(value: Any, active: set[int] | None = None) -> None:
    """共享 YAML 锚点允许，自引用锚点拒绝；所有嵌套数值必须有限。"""
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError('配置不能包含 NaN 或 Inf')
    if not isinstance(value, (dict, list, tuple)):
        return
    active = set() if active is None else active
    identity = id(value)
    if identity in active:
        raise ValueError('配置存在循环 YAML 引用')
    active.add(identity)
    try:
        if isinstance(value, dict):
            _mapping(value, '配置')
        for item in value.values() if isinstance(value, dict) else value:
            _validate_tree(item, active)
    finally:
        active.remove(identity)


def _assign(values: dict[str, Any], target: tuple[str, ...], item: Any, source: str) -> None:
    destination = values if len(target) == 1 else values.setdefault(target[0], {})
    if target[-1] in destination:
        raise ValueError(f'配置碰撞：{source} 与 {".".join(target)} 重复指定同一项')
    destination[target[-1]] = deepcopy(item)


def _normalize_fields(values: Any) -> dict[str, Any]:
    """每个继承层先检查版本及未知键，旧父配置不能被 schema:3 子层覆盖洗白。"""
    values = _mapping(values, '配置根节点')
    if 'schema_version' in values and (type(values['schema_version']) is not int or values['schema_version'] != 3):
        raise ValueError('此入口只接受 schema_version: 3；拒绝 v2 配置及旧检查点')
    canonical = {spec.name for spec in fields(Config)}
    _known_keys(values, canonical | set(TOP_LEVEL_FIELD_MAP) | {'optimizer_args'}, 'Config')
    normalized: dict[str, Any] = {}
    for name in canonical & values.keys():
        item = values[name]
        if name in _SECTION_FIELDS:
            _known_keys(_mapping(item, name), _SECTION_FIELDS[name], name)
        normalized[name] = deepcopy(item)
    for name, target in TOP_LEVEL_FIELD_MAP.items():
        if name in values:
            _assign(normalized, target, values[name], name)
    if 'optimizer_args' in values:
        optimizer = _mapping(values['optimizer_args'], 'optimizer_args')
        _known_keys(optimizer, set(OPTIMIZER_FIELD_MAP), 'optimizer_args')
        for name, item in optimizer.items():
            _assign(normalized, OPTIMIZER_FIELD_MAP[name], item, f'optimizer_args.{name}')
    return normalized


def _construct(cls: type, values: dict[str, Any]):
    _mapping(values, cls.__name__)
    _known_keys(values, {spec.name for spec in fields(cls)}, cls.__name__)
    return cls(**values)


def _validate_scalar_types(value: Any) -> None:
    """bool 不能冒充 int，所有标量类型必须与公开 dataclass 声明一致。"""
    for spec in fields(value):
        item, expected = getattr(value, spec.name), spec.type
        if expected in (int, 'int') and type(item) is not int:
            raise ValueError(f'{type(value).__name__}.{spec.name} 必须为整数')
        if expected in (bool, 'bool') and type(item) is not bool:
            raise ValueError(f'{type(value).__name__}.{spec.name} 必须为布尔值')
        if expected in (str, 'str') and not isinstance(item, str):
            raise ValueError(f'{type(value).__name__}.{spec.name} 必须为字符串')
        if expected in (float, 'float') and (type(item) not in (int, float) or not math.isfinite(item)):
            raise ValueError(f'{type(value).__name__}.{spec.name} 必须为有限数值')


def _positive_ints(values: dict[str, Any], names: tuple[str, ...], label: str, *, zero: bool = False) -> None:
    for name in names:
        value = values[name]
        if type(value) is not int or value < (0 if zero else 1):
            raise ValueError(f'{label}.{name} 必须为{"非负" if zero else "正"}整数')


def _finite_number(value: Any, label: str, *, minimum: float = 0.) -> None:
    if type(value) not in (int, float) or not math.isfinite(value) or value < minimum:
        raise ValueError(f'{label} 必须为不小于 {minimum} 的有限数值')


def _validate_optimizer(training: TrainingConfig) -> None:
    """配置读取不导入 Torch；与构建器使用同一组受支持超参数。"""
    if training.optimizer_cls not in ('modules.optimizer.muon.Muon_AdamW', 'torch.optim.AdamW'):
        raise ValueError('optimizer_cls 只支持项目 Muon_AdamW 或显式 torch.optim.AdamW')
    allowed = {
        'muon_args': {'weight_decay', 'momentum', 'nesterov', 'ns_steps'},
        'adamw_args': {'weight_decay', 'betas', 'eps', 'amsgrad', 'maximize', 'foreach', 'fused',
                       'capturable', 'differentiable'},
    }
    for label, names in allowed.items():
        args = _mapping(getattr(training, label), f'training.{label}')
        _known_keys(args, names, f'training.{label}')
        for name, value in args.items():
            if name in ('nesterov', 'amsgrad', 'maximize', 'capturable', 'differentiable'):
                if type(value) is not bool:
                    raise ValueError(f'{label}.{name} 必须为布尔值')
            elif name in ('foreach', 'fused'):
                if value is not None and type(value) is not bool:
                    raise ValueError(f'{label}.{name} 必须为布尔值或 null')
            elif name == 'ns_steps':
                if type(value) is not int or not 1 <= value <= 20:
                    raise ValueError('muon_args.ns_steps 必须为 1..20 的整数')
            elif name == 'betas':
                if not isinstance(value, (list, tuple)) or len(value) != 2:
                    raise ValueError('adamw_args.betas 必须包含两个 [0,1) 数值')
                for beta in value:
                    _finite_number(beta, 'adamw_args.beta')
                    if beta >= 1:
                        raise ValueError('adamw_args.beta 必须小于 1')
            else:
                _finite_number(value, f'{label}.{name}')
                if (name == 'eps' and value <= 0) or (name == 'momentum' and value >= 1):
                    raise ValueError(f'{label}.{name} 越界')
    adam = training.adamw_args
    if adam.get('capturable') or adam.get('differentiable') or (adam.get('foreach') and adam.get('fused')):
        raise ValueError('不支持图捕获/可微 AdamW，且 foreach 与 fused 不能同时开启')


def config_from_dict(values: dict[str, Any]) -> Config:
    """从有效字典严格恢复 v3；版本必须显式提供，绝不升级缺版本或 v2 字典。"""
    _validate_tree(values)
    values = _normalize_fields(values)
    if values.get('schema_version') != 3:
        raise ValueError('v3 配置必须显式提供 schema_version: 3；拒绝缺版本旧配置')
    for name, cls in _SECTION_CLASSES.items():
        if name in values:
            values[name] = _construct(cls, values[name])
    defaults = Config()
    for name in ('audio', 'data'):
        values[name] = {**getattr(defaults, name), **values.get(name, {})}
    config = _construct(Config, values)
    m, t, loss, analysis = config.model, config.training, config.loss, config.analysis
    for section in (config, m, t, loss, analysis):
        _validate_scalar_types(section)
    if config.task not in ('variance', 'acoustic'):
        raise ValueError('v3 task 只支持 variance 或 acoustic')
    formal_structure = (m.hidden_size, m.num_heads, m.encoder_layers, m.state_layers,
                        m.phonator_layers, m.flow_layers, m.ffn_multiplier, m.kernel_size)
    if formal_structure != (768, 12, 8, 4, 12, 8, 4, 15):
        raise ValueError('正式配置固定 768d/12heads/8,4,12,8 层/FFN4/kernel15；小模型只允许内部单元 fixture')
    if min(m.encoder_layers, m.state_layers, m.phonator_layers, m.flow_layers, m.ffn_multiplier, m.state_stride) < 1:
        raise ValueError('模型层数、FFN 倍数及 stride 必须为正整数')
    if m.kernel_size < 3 or m.kernel_size % 2 == 0 or not 0 <= m.dropout < 1 or not 0 <= m.drop_path_rate < 1:
        raise ValueError('模型卷积核或 dropout/drop_path_rate 无效')
    if m.mel_std <= 0 or m.pitch_limit_cents <= 0 or not 0 < m.voicing_threshold < 1 or not 0 <= m.reflow_t0 < 1:
        raise ValueError('Mel 尺度、音高范围、清浊阈值或 Reflow 起点无效')
    if not (type(m.gradient_checkpointing) is bool or m.gradient_checkpointing == 'flow_only'):
        raise ValueError('model.gradient_checkpointing 必须为 true/false/flow_only')
    if min(m.encoder_layers, m.state_layers, m.phonator_layers, m.flow_layers, m.ffn_multiplier, m.state_stride) < 1:
        raise ValueError('模型层数、FFN 倍数及 stride 必须为正整数')
    if m.kernel_size < 3 or m.kernel_size % 2 == 0 or not 0 <= m.dropout < 1 or not 0 <= m.drop_path_rate < 1:
        raise ValueError('模型卷积核或 dropout/drop_path_rate 无效')
    if m.mel_std <= 0 or m.pitch_limit_cents <= 0 or not 0 < m.voicing_threshold < 1 or not 0 <= m.reflow_t0 < 1:
        raise ValueError('Mel 尺度、音高范围、清浊阈值或 Reflow 起点无效')
    if m.flow_steps != 8 or m.source_filter_revision != 3 or not 0 < m.source_filter_residual_limit <= .25:
        raise ValueError('v3 要求 flow_steps=8、source_filter_revision=3 和 (0,.25] 残差预算')
    if loss.objective_version != 3 or loss.waveform_gradient_mode != 'coupled':
        raise ValueError('v3 要求 objective_version=3 和 waveform_gradient_mode=coupled')
    if not 1. <= loss.glide_edge_weight <= 2. or not 0. <= loss.glide_edge_seconds <= .15:
        raise ValueError('H 滑腔边界权重须在[1,2]，窗口须在[0,0.15]秒')
    if not 1. <= t.dynamic_range_oversample_max <= 2.:
        raise ValueError('H 动态采样倍率须在[1,2]，禁止超过2倍')
    if t.validation_acoustic_checkpoint is not None:
        training_path(t.validation_acoustic_checkpoint)
    for name, value in asdict(loss).items():
        if name not in ('waveform_gradient_mode', 'waveform_stft_sizes') and value < 0:
            raise ValueError(f'loss.{name} 必须为非负数')
    if (not isinstance(loss.waveform_stft_sizes, list)
            or loss.waveform_stft_sizes != [256, 512, 1024, 2048, 4096]
            or any(type(size) is not int for size in loss.waveform_stft_sizes)):
        raise ValueError('v3 波形 STFT 必须使用 [256,512,1024,2048,4096] 五种窗长')
    if analysis.observation_dim != 119 or analysis.supervised_observation_dim != 117:
        raise ValueError('实际 analyzer metadata 为 119 维接口，其中 117 维受监督')
    if not 0 < analysis.periodicity_threshold < 1:
        raise ValueError('analysis.periodicity_threshold 必须在 (0,1)')
    if analysis.vr_device not in ('cpu', 'cuda', 'auto'):
        raise ValueError('analysis.vr_device 只允许 cpu/cuda/auto')
    if not 0 <= analysis.min_observation_quality <= 1 or analysis.neighbor_max_gap_seconds < 0:
        raise ValueError('观测质量应在[0,1]且相邻间隔应非负')
    if not -120 <= analysis.minimum_rms_dbfs <= 0:
        raise ValueError('minimum_rms_dbfs 必须在[-120,0] dBFS内')
    for probability in (t.context_prob_zero, t.context_neighbor_prob):
        if not 0 <= probability <= 1:
            raise ValueError('只读前窗概率必须在[0,1]')
    if not 0 < t.context_min_seconds <= t.context_neighbor_min_seconds <= t.context_max_seconds <= 4:
        raise ValueError('前窗要求0<min<=neighbor_min<=max<=4秒')
    if not .15 <= t.context_sp_min_seconds <= t.context_sp_max_seconds <= .30:
        raise ValueError('前窗SP必须为0.15~0.30秒')
    if not 0 <= t.aco_state_jitter_std_min <= t.aco_state_jitter_std_max <= .1:
        raise ValueError('状态微抖动std必须满足0<=min<=max<=0.1')
    for name in ('sample_rate', 'hop_size', 'n_fft', 'win_size', 'num_mels'):
        _positive_ints(config.audio, (name,), 'audio')
    if tuple(config.audio[name] for name in ('sample_rate', 'hop_size', 'num_mels')) != (44100, 512, 128):
        raise ValueError('当前冻结 PC-NSF 要求 44100 Hz、hop=512、128 Mel')
    if not 0 <= loss.harmonic_frequency_min_hz < loss.harmonic_frequency_max_hz <= config.audio['sample_rate'] / 2:
        raise ValueError('谐波峰谷监督频段越界')
    if config.audio['win_size'] > config.audio['n_fft']:
        raise ValueError('audio.win_size 不能超过 n_fft')
    for name in ('fmin', 'fmax'):
        _finite_number(config.audio[name], f'audio.{name}')
    if not config.audio['fmin'] < config.audio['fmax'] <= config.audio['sample_rate'] / 2:
        raise ValueError('Mel 频率上下限越界')
    if t.device not in ('cpu', 'cuda', 'auto') or t.precision not in ('fp32', 'bf16', 'fp16'):
        raise ValueError('device 只支持 cpu/cuda/auto，precision 只支持 fp32/bf16/fp16')
    positive_names = ('max_steps', 'accumulate_grad_batches', 'max_batch_frames', 'max_batch_size',
                      'validate_every', 'save_every', 'log_every', 'keep_checkpoints', 'lr_decay_steps',
                      'lr_slow_start_reference_steps', 'resource_interval', 'prefetch_factor',
                      'tensorboard_media_interval', 'waveform_samples', 'waveform_batch_size',
                      'waveform_batch_frames', 'flow_endpoint_samples', 'validation_cpu_threads', 'ema_update_every')
    _positive_ints(asdict(t), positive_names, 'training')
    nonnegative_names = ('warmup_steps', 'lr_slow_start_steps', 'num_workers', 'permanent_ckpt_start',
                         'permanent_ckpt_interval', 'min_workers', 'max_workers', 'cpu_threads',
                         'gpu_memory_reserve_mb', 'num_valid_plots', 'teacher_hold_steps')
    _positive_ints(asdict(t), nonnegative_names, 'training', zero=True)
    if not 0 <= t.seed < 2**63 or t.learning_rate <= 0 or t.weight_decay < 0 or t.grad_clip <= 0:
        raise ValueError('随机种子、学习率、衰减或梯度裁剪无效')
    if t.lr_scheduler != 'warmup_step' or t.min_learning_rate != 0 or not 0 < t.lr_decay_gamma < 1:
        raise ValueError('v3 仅支持无固定下限的 warmup_step 及 (0,1) 衰减倍率')
    if t.lr_slow_start_steps and not t.warmup_steps < t.lr_slow_start_steps < t.lr_slow_start_reference_steps:
        raise ValueError('固定缓降分界必须介于 warmup 与参考周期之间，与 max_steps 无关')
    if not 0 <= t.ema_decay < 1 or not 0 < t.resource_memory_fraction < 1 or t.max_workers < t.min_workers or t.max_workers > 64:
        raise ValueError('EMA、自适应资源比例或 worker 范围无效')
    if t.ema_device not in ('auto', 'cuda', 'cpu'):
        raise ValueError('training.ema_device 必须为 auto/cuda/cpu')
    if t.cache_verify_mode not in ('once', 'every_read'):
        raise ValueError('training.cache_verify_mode 必须为 once/every_read')
    if t.compile_mode not in ('default', 'reduce-overhead', 'max-autotune', 'max-autotune-no-cudagraphs'):
        raise ValueError('training.compile_mode 不是受支持的编译模式')
    if t.float32_matmul_precision not in ('highest', 'high', 'medium'):
        raise ValueError('training.float32_matmul_precision 必须为 highest/high/medium')
    if t.devices != 'auto' and (type(t.devices) is not int or t.devices < 1):
        raise ValueError('devices 只支持 auto 或正整数')
    if t.distributed_backend not in ('auto', 'gloo', 'nccl'):
        raise ValueError('distributed_backend 只支持 auto/gloo/nccl')
    if t.validation_device not in ('cpu', 'cuda', 'auto') and not (
            t.validation_device.startswith('cuda:') and t.validation_device[5:].isdigit()):
        raise ValueError('validation_device 必须为 cpu/cuda/auto 或 cuda:<索引>')
    if t.teacher_device not in ('cpu', 'cuda', 'auto') and not (
            t.teacher_device.startswith('cuda:') and t.teacher_device[5:].isdigit()):
        raise ValueError('teacher_device 必须为 cpu/cuda/auto 或 cuda:<索引>')
    if not .5 <= t.waveform_min_seconds <= t.waveform_max_seconds <= 1.:
        raise ValueError('v3 波形片段必须在 0.5–1.0 秒内')
    if t.flow_endpoint_execution not in ('direct_trimmed', 'checkpointed'):
        raise ValueError('flow_endpoint_execution 只支持 direct_trimmed/checkpointed')
    if not 0 <= t.oral_gain_probability <= 1 or not 0 < t.oral_gain_max_db <= 6.:
        raise ValueError('D 增益概率必须在 [0,1]，最大增益须在 (0,6] dB，禁止强扰动代替声学监督')
    if t.acoustic_condition_mode not in ('embedded', 'online') or t.teacher_decay_steps < 1 or not 0 <= t.teacher_min_ratio <= 1:
        raise ValueError('声学条件模式或教师日程无效')
    for name in ('target_speakers', 'frozen_params'):
        patterns = getattr(t, name)
        if not isinstance(patterns, list) or any(not isinstance(item, str) or not item.strip() for item in patterns):
            raise ValueError(f'training.{name} 必须为非空字符串列表（允许空列表）')
        if len(patterns) != len(set(patterns)):
            raise ValueError(f'training.{name} 不能重复')
    for name in ('init_checkpoint', 'variance_checkpoint'):
        value = getattr(t, name)
        if value is not None:
            training_path(value)
    if t.dataset_stage not in ('pretrain', 'finetune'):
        raise ValueError('dataset_stage 仅支持 pretrain/finetune，与任务 VAR/ACO 独立')
    if t.init_checkpoint and t.dataset_stage != 'finetune':
        raise ValueError('跨阶段初始化只允许用于 finetune')
    if t.target_speakers and t.dataset_stage != 'finetune':
        raise ValueError('目标歌手子集仅用于 finetune')
    for name in ('pretrain_learning_rate', 'finetune_learning_rate'):
        _finite_number(getattr(t, name), 'training.' + name)
        if getattr(t, name) <= 0:
            raise ValueError(name + ' 必须为正数')
    _positive_ints(asdict(t), ('pretrain_warmup_steps', 'finetune_warmup_steps'), 'training', zero=True)
    for label, filename in (('training.acoustic_cache_filename', t.acoustic_cache_filename),
                            ('analysis.filename', analysis.filename)):
        if not filename.strip() or filename in ('.', '..') or any(char in filename for char in '/\\:'):
            raise ValueError(f'{label} 只能为跨平台普通文件名，不能含路径或盘符')
    for name in ('max_phrase_seconds', 'min_phrase_seconds', 'validation_fraction', 'alignment_tolerance_seconds'):
        _finite_number(config.data[name], f'data.{name}')
    if not 0 < config.data['min_phrase_seconds'] < config.data['max_phrase_seconds'] or not 0 < config.data['validation_fraction'] < 1:
        raise ValueError('数据片段时长或验证比例越界')
    if config.data['channel_policy'] not in ('reject', 'mean') or config.data['missing_score'] != 'reject':
        raise ValueError('声道策略只支持 reject/mean，缺乐谱必须拒绝')
    if config.data['pitch_device'] not in ('cpu', 'cuda', 'auto') or config.data['rest_voicing_policy'] not in ('mask', 'reject'):
        raise ValueError('数据音高设备或休止冲突策略无效')
    _validate_optimizer(t)
    _configuration_path(config.dataset_config)
    for value in (config.vocoder_checkpoint, config.pitch_checkpoint, analysis.analyzer_model,
                  analysis.analyzer_metadata, analysis.pitch_model, analysis.pitch_metadata, analysis.vr_checkpoint):
        project_path(value)
    training_path(t.output_dir)
    prepared_cache_path(t.prepared_dir, allow_base=True)
    return config


class _UniqueKeyLoader(yaml.SafeLoader):
    """拒绝重复键和 << 合并，主配置仅使用一种显式跨文件继承语义。"""

    def construct_mapping(self, node, deep=False):
        if not isinstance(node, yaml.MappingNode):
            raise ValueError('YAML 配置必须使用映射节点')
        result = {}
        for key_node, value_node in node.value:
            if key_node.tag == 'tag:yaml.org,2002:merge':
                raise ValueError('主配置不支持 YAML << 合并，请使用 base_config 列表')
            key = self.construct_object(key_node, deep=deep)
            if not isinstance(key, str):
                raise ValueError(f'YAML 配置键必须为字符串，行 {key_node.start_mark.line + 1}')
            if key in result:
                raise ValueError(f'YAML 存在重复键 {key!r}，行 {key_node.start_mark.line + 1}')
            result[key] = self.construct_object(value_node, deep=deep)
        return result


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """映射递归覆盖，列表/标量整体替换，锚点与读取缓存均使用独立副本。"""
    merged = deepcopy(base)
    for name, value in override.items():
        merged[name] = (_deep_merge(merged[name], value)
                        if name in merged and isinstance(merged[name], dict) and isinstance(value, dict)
                        else deepcopy(value))
    return merged


def load_config(path: str | Path = 'configs/base.yaml', *, overlays: list[str | Path] | None = None) -> Config:
    """继承路径和 overlay 均相对项目根；最后一个 overlay 具有最高优先级。

    例如 load_config('configs/acoustic.yaml', overlays=['configs/cloud.yaml'])。
    overlay 只声明环境差异，不复制任务或宽度；可在 Windows 读取并核验云端配置。
    """
    cache: dict[Path, dict[str, Any]] = {}
    active: list[Path] = []

    def read(relative: str | Path) -> dict[str, Any]:
        resolved = _configuration_path(relative)
        if resolved in active:
            chain = ' -> '.join(item.relative_to(PROJECT_ROOT).as_posix() for item in (*active, resolved))
            raise ValueError(f'base_config 存在循环继承：{chain}')
        if resolved in cache:
            return deepcopy(cache[resolved])
        display = resolved.relative_to(PROJECT_ROOT).as_posix()
        active.append(resolved)
        try:
            with resolved.open(encoding='utf-8-sig') as handle:
                raw = yaml.load(handle, Loader=_UniqueKeyLoader)
            _validate_tree(raw)
            raw = dict(_mapping(raw, '配置根节点'))
            parents = raw.pop('base_config', [])
            if not isinstance(parents, list) or any(not isinstance(item, str) or not item.strip() for item in parents):
                raise ValueError('base_config 必须为相对路径字符串列表')
            normalized = _normalize_fields(raw)
            merged: dict[str, Any] = {}
            seen: set[Path] = set()
            for parent in parents:
                canonical = _configuration_path(parent)
                if canonical in seen:
                    raise ValueError(f'base_config 重复引用：{parent}')
                seen.add(canonical)
                merged = _deep_merge(merged, read(parent))
            merged = _deep_merge(merged, normalized)
            cache[resolved] = merged
            return deepcopy(merged)
        except (ValueError, yaml.YAMLError) as error:
            raise ValueError(f'{display}：{error}') from error
        finally:
            active.pop()

    merged = read(path)
    if overlays is not None and (not isinstance(overlays, list) or any(not isinstance(item, (str, Path)) for item in overlays)):
        raise ValueError('overlays 必须为项目相对配置路径列表')
    seen = {_configuration_path(path)}
    for overlay in overlays or []:
        canonical = _configuration_path(overlay)
        if canonical in seen:
            raise ValueError(f'overlay 重复引用：{overlay}')
        seen.add(canonical)
        merged = _deep_merge(merged, read(overlay))
    return config_from_dict(merged)


def config_fingerprint(config: Config) -> str:
    """完整有效值参与 SHA256；继承写法和字典键顺序不影响指纹。"""
    payload = json.dumps(config.to_dict(), sort_keys=True, ensure_ascii=False, allow_nan=False).encode('utf-8')
    return hashlib.sha256(payload).hexdigest()


def inference_config_fingerprint(config: Config, saved: dict) -> str:
    """只允许推理读取 H 之前的完整配置，不放宽训练断点的严格身份。

    H 新字段全是训练目标、采样和验证选项，不进入模型数学图。旧声库保存配置
    没有这些字段时按原字段集合验签；其它缺项、别名或配置篡改仍须立即拒绝。
    """
    values = config.to_dict()
    optional = {'loss': ('lf_cycle_coherence', 'glottal_tilt', 'state_coupling_diff',
        'glide_edge_weight', 'glide_edge_seconds'),
        'training': ('dynamic_range_oversample', 'dynamic_range_oversample_max',
            'validation_acoustic_checkpoint')}
    for section, names in optional.items():
        for name in names:
            if name not in saved.get(section, {}):
                values[section].pop(name)
    if values != saved:
        raise ValueError('检查点根 config_hash 必须绑定完整有效配置，不能缺少模型或音频字段')
    payload = json.dumps(values, sort_keys=True, ensure_ascii=False, allow_nan=False).encode('utf-8')
    return hashlib.sha256(payload).hexdigest()
