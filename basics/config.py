"""统一模型的严格配置：根目录相对继承、显式字段映射及 checkpoint 嵌套还原。

加载配置只读取 YAML，不探测音频、不生成外部标签，也不创建模型或优化器。
顶层便于编辑的字段最终均写入同一个 Config；不存在三个模型或三个训练阶段。
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any
import json
import math
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def project_path(value: str | Path, *, output: bool = False) -> Path:
    """仅接受非空相对路径；输出及主配置继承必须限制在真实项目目录内。

    原始数据和权重读路径仍可使用已授权的上级目录；resolve 同时消除 ..
    并检查符号链接的真实目标，不能通过链接把输出导向项目外。
    """
    if not isinstance(value, (str, Path)) or not str(value).strip():
        raise ValueError('项目配置路径必须为非空相对路径')
    path = Path(value)
    if path.is_absolute() or path.drive or path.root:
        raise ValueError(f'项目配置必须使用相对路径：{value}')
    resolved = (PROJECT_ROOT / path).resolve()
    if output and not resolved.is_relative_to(PROJECT_ROOT):
        raise ValueError(f'输出或配置文件不能离开项目目录：{value}')
    return resolved


@dataclass
class ModelConfig:
    hidden_size: int = 256
    num_heads: int = 4
    encoder_layers: int = 4
    state_layers: int = 3
    phonator_layers: int = 6
    flow_layers: int = 4
    ffn_multiplier: int = 3
    kernel_size: int = 15
    dropout: float = .1
    state_stride: int = 4
    gradient_checkpointing: bool = True
    pitch_limit_cents: float = 1200
    mel_mean: float = -5
    mel_std: float = 3
    flow_steps: int = 8
    reflow_t0: float = .4
    # 学习到的清浊分数判定阈值。旧模型默认 0.5，正式 Variance 可独立校定。
    voicing_threshold: float = .5
    # 0/1 保留旧检查点；2 在 PC-NSF 同一相位及内部激励上提供有界补充。
    source_filter_revision: int = 0
    # 新正式程序只支持四轴独立声区；旧产品冻结在test归档，不经此训练入口。
    # 旧checkpoint必须由读取器显式拒绝，不能以数据类默认值冒充新能力。
    registration_control_revision: int = 2
    # 1为ACO增加独立歌手残差：声学读出和Reflow均直接读取同一歌手向量。
    # 旧断点未保存此键时仍为0；不能把新增结构冒充原配置严格续训。
    acoustic_identity_revision: int = 0
    # 版本1保留旧学习型共享身份；版本2使用完整训练歌手表的等权均值，
    # 不新增参数。旧PT缺省0；各版本缺省/100%声线均使用原歌手表。
    speaker_base_revision: int = 0
    # 0保留整句相位；1使用音符局部相位和周期幅度锚点，不改变公开声乐轴。
    variance_vibrato_revision: int = 0
    # 1将周期载波的两维从旧慢轮廓/声学代理条件中隔离；旧父原在-1附近
    # 训练，重定心后不能让载波开关同时制造无关的平均音高/音色代理偏移。
    variance_vibrato_condition_revision: int = 0
    # 1保留一份冻结旧StateHead维持非载波17轴；2另固定已冻结planner的模式。
    # 3用于从零联合训练：同形legacy_prior学习17轴，prior学习载波；载波和
    # phase只读取已断开上游梯度的条件，两个分支自身仍正常训练。
    # 默认0不创建附加模块，旧检查点的参数键与原前向保持。
    variance_carrier_branch_revision: int = 0


@dataclass
class LossConfig:
    # 版本 3 的内部声乐状态只从录音和乐谱拟合，不再接收声乐标签。
    objective_version: int = 3
    posterior_mel: float = 1
    prior_mel: float = 1
    pitch: float = .2
    voicing: float = .1
    duration: float = .05
    kl: float = .001
    kl_free_nats: float = .02
    kl_warmup_steps: int = 6000
    state_smoothness: float = .001
    flow: float = .5
    flow_start_step: int = 3000
    flow_warmup_steps: int = 6000
    flow_backbone_grad: float = 1.
    # 1 保留历史噪声→GT训练桥；2 从部署可得的噪声/粗谱初态学习到GT。
    # 这是训练目标版本，不改变模型张量、推理时钟或声码器权重。
    reflow_bridge_revision: int = 1
    # 低能项仍重建真实录音频谱，不把呼吸/清辅音压成零。默认0保持旧行为。
    low_energy_mel: float = 0.
    low_energy_logmel_threshold: float = -8.
    low_energy_start_step: int = 0
    low_energy_warmup_steps: int = 0
    # 默认关闭的部署八步 Heun 终点监督；只校准 Flow，不回传到 Mel 主干。
    flow_endpoint_full: float = 0.
    flow_endpoint_low: float = 0.
    flow_endpoint_low_logmel_threshold: float = -8.
    flow_endpoint_start_step: int = 0
    flow_endpoint_warmup_steps: int = 64
    flow_endpoint_chunk_size: int = 4
    # 复用原单次velocity的线性训练路径终点代理；不是部署Heun终点。
    # 默认0完全保持原Flow调用；只有主线显式迁移并接入后才可开启。
    flow_velocity_terminal: float = 0.
    # 1保留原训练velocity代理；2复用训练条件、额外一次部署t0速度。
    # 两者都不是八步Heun实际终点，默认1避免旧配置语义静默变化。
    flow_velocity_terminal_revision: int = 1
    flow_velocity_terminal_logmel_threshold: float = -8.
    flow_velocity_terminal_start_step: int = 0
    flow_velocity_terminal_warmup_steps: int = 64
    # 演唱高频真实Mel与纹理补充，默认关闭；与静段辅助独立计量。
    # 不改变波形source_only边界、推理结构或冻结声码器权重。
    singing_texture: float = 0.
    flow_singing_texture: float = 0.
    singing_texture_frequency_hz: float = 5000.
    singing_texture_window_frames: int = 9
    singing_texture_start_step: int = 0
    singing_texture_warmup_steps: int = 64
    # 默认关闭的时间/跨频带/中频结构补充；它是录音频谱代理，非立体感真值。
    # 两条路径独立计权，Flow复用已有一次起点预测，不新增声码器或积分调用。
    singing_structure: float = 0.
    flow_singing_structure: float = 0.
    singing_structure_start_step: int = 0
    singing_structure_warmup_steps: int = 64
    # 0保留旧起点纹理；正数将原Flow纹理平滑迁往K条完整乐句的真实Heun终点。
    # 不添加波形梯度，不改主Mel/velocity全批；该路径仅由显式候选配置开启。
    flow_singing_endpoint_samples: int = 0
    flow_singing_endpoint_start_step: int = 0
    flow_singing_endpoint_warmup_steps: int = 64
    # 独立 Variance 的代理通道及 Acoustic 样本域目标，各自渐入。
    # 清音类在 balanced BCE 中的风险权重；0.5 对两类等权。
    clear_voice_loss_share: float = .5
    proxy_voicing: float = .03
    acoustic_proxy: float = .025
    proxy_anti_collapse: float = .005
    # 0保留旧预测方差下界；1用同向协方差使常量代理仍获得恢复梯度。
    # 仅改变显式选择的VAR训练目标，不增加模型参数或修改旧推理接口。
    variance_spread_revision: int = 0
    # 新音高目标仅在版本1开启：20cents转折与同音符有声轮廓监督。
    variance_pitch_revision: int = 0
    variance_pitch_beta: float = .2
    variance_pitch_delta: float = 0.
    # 保留绝对时长目标，额外约束部署真实expm1分配的音符内比例。
    variance_duration_ratio: float = 0.
    # 仅显式新版VAR使用：观测支持帧改为平滑主轮廓＋相位无关周期解释。
    # 默认零保留所有旧检查点的训练行为，不能仅靠改导出JSON伪装采用。
    variance_vibrato_residual: float = 0.
    variance_vibrato_extent: float = 0.
    variance_vibrato_rate: float = 0.
    variance_vibrato_rate_health: float = 0.
    # 版本0保全历史不确定区间目标；版本1以观测质量加权、直接回归目标，
    # 不再把检测器的入窗阈值或观测不确定度变成预测输出的免罚带。
    # 版本2仅把幅度误差换成固定log1p相对尺度，频率沿用版本1。
    variance_vibrato_target_revision: int = 0
    variance_vibrato_parameter_beta: float = .05
    # 版本1分别归一周期/直音类的录音质量，再按有效窗口数量合并。
    # 不改变检测器或类内质量排序，避免两类置信分数尺度不同形成隐含先验。
    variance_vibrato_balance_revision: int = 0
    # 冻结旧VAR状态仅保护与既有ACO的工作坐标对齐，不是人工声乐真值。
    variance_state_anchor: float = 0.
    # 用同次发音内的频带比做弱方向比较；0 保留旧权重/旧目标的行为。
    proxy_direction: float = 0.
    # 默认兼容原模型。新版 Variance 配置开启带质量和有效掩码的相对构音辅助。
    articulation_direction: float = 0.
    articulation_start_step: int = 200
    articulation_warmup_steps: int = 1000
    proxy_start_step: int = 200
    proxy_warmup_steps: int = 1000
    waveform: float = .03
    waveform_start_step: int = 1000
    waveform_warmup_steps: int = 2000
    # 旧检查点默认保留完整梯度；新版只校准声门补充头，阻断主声学／Mel。
    waveform_gradient_mode: str = 'full'


@dataclass
class TrainingConfig:
    seed: int = 20261121
    device: str = 'cuda'
    precision: str = 'bf16'
    max_steps: int = 100000
    learning_rate: float = .0002
    min_learning_rate: float = .00002
    warmup_steps: int = 2000
    # 缺省保留旧PT的余弦语义；正式新训YAML显式选择warmup_step。
    # 固定步长/倍率只描述衰减时钟，不从max_steps推导，延长训练不重排曲线。
    lr_scheduler: str = 'warmup_cosine'
    lr_decay_steps: int = 5000
    lr_decay_gamma: float = .8
    # 0保持纯StepLR；启用时先使用固定参考周期的缓慢余弦前段，
    # 再从分界点实际LR接上固定StepLR。参考周期与max_steps无关。
    lr_slow_start_steps: int = 0
    lr_slow_start_reference_steps: int = 100000
    weight_decay: float = .01
    # 使用项目内的 DS 风格实现；Embedding/偏置等仍由组合中的 AdamW 处理。
    optimizer_cls: str = 'modules.optimizer.muon.Muon_AdamW'
    muon_args: dict[str, Any] = field(default_factory=lambda: {
        'weight_decay': .1, 'momentum': .95, 'nesterov': True, 'ns_steps': 5})
    adamw_args: dict[str, Any] = field(default_factory=lambda: {'weight_decay': 0.0})
    grad_clip: float = 1
    accumulate_grad_batches: int = 8
    max_batch_frames: int = 1200
    max_batch_size: int = 2
    num_workers: int = 0
    validate_every: int = 1000
    save_every: int = 1000
    log_every: int = 25
    keep_checkpoints: int = 5
    permanent_ckpt_start: int = 10000
    permanent_ckpt_interval: int = 10000
    # 监控文件均落在当前实验内，恢复时继续使用同一个 TensorBoard run。
    tensorboard: bool = True
    tensorboard_media_interval: int = 4000
    num_valid_plots: int = 5
    val_with_vocoder: bool = True
    finetune_enabled: bool = False
    finetune_ckpt_path: str | None = None
    finetune_ignored_params: list[str] = field(default_factory=list)
    finetune_strict_shapes: bool = True
    # 微调显式选择完整EMA父；普通断点恢复仍恢复各自model/EMA与优化器。
    finetune_use_ema: bool = False
    freezing_enabled: bool = False
    frozen_params: list[str] = field(default_factory=list)
    # 自动调节只改变执行资源；不改变精度、逻辑批次或整句注意力。
    adaptive_resources: bool = True
    resource_interval: int = 50
    min_workers: int = 0
    max_workers: int = 8
    prefetch_factor: int = 2
    pin_memory: bool = True
    cpu_threads: int = 0
    resource_memory_fraction: float = .8
    gpu_memory_reserve_mb: int = 1024
    gpu_prefetch: bool = True
    # auto 在启动时按可见 GPU 确定进程数；运行中不热改进程组。
    devices: str | int = 'auto'
    distributed_backend: str = 'auto'
    ema_decay: float = .999
    # 训练过程与最终发布声库分开；ONNX 默认导出到 artifacts/<实验名>。
    output_dir: str = 'checkpoints/test_v2'
    prepared_dir: str = 'data/test_v2'
    variance_checkpoint: str | None = None
    variance_state_anchor_path: str | None = None
    teacher_hold_steps: int = 2000
    teacher_decay_steps: int = 8000
    teacher_min_ratio: float = .2
    # 0保留原插值；1抽整句F0/UV端点；2仅在共同有声帧抽完整F0，概率沿用原日程。
    teacher_sampling_revision: int = 0
    # 仅Acoustic identity1/2的训练整句非载波状态扰动；默认0保持旧路径。
    acoustic_identity_state_dropout: float = 0.0
    # 音素本身已有语言前缀；训练时按句扰动冗余language_id，检验语言/身份
    # 绑定。默认0保留原路径，不改音素、歌手、时序、表现条件或真实目标。
    acoustic_identity_language_augmentation: float = 0.0
    # 显式身份适配候选：同时形变同音素的条件与Mel，不改源文件或推理时序。
    # 默认0不构造随机流；波形辅助不能消费形变后的Mel与未形变的原波形。
    acoustic_identity_timing_augmentation: float = 0.0
    # 仅版本1保留完整训练乐句的中立端点/中间身份采样及可恢复局部随机流。
    # 版本0/2必须均为0；版本2的训练曝光沿用原身份，不采样平均身份。
    speaker_base_probability: float = 0.0
    speaker_interpolation_probability: float = 0.0
    # 旧配置保留在线教师；新版声学训练读取离线绑定的表现条件与波形。
    acoustic_condition_mode: str = 'online'
    acoustic_cache_filename: str = 'training_cache.data'
    # 声码器目标独立分组，限制辅助图峰值，不改变主模型的完整乐句批次。
    waveform_batch_size: int = 8
    waveform_batch_frames: int = 8192
    # 0为完整波形辅助批次，旧配置缺键时仍走全量；正整数仅用于Acoustic
    # source_only辅助估计。严格恢复须消费断点策略，不能以此默认值改旧策略。
    waveform_samples: int = 0
    # 真实八步终点辅助默认保留所选整句的有效上下文，省去尾填充与局部重算。
    # checkpointed 显式回退旧执行路径；只改变执行方式，不改变目标或抽样。
    flow_singing_endpoint_execution: str = 'direct_trimmed'
    # 存量配置保持同步验证；独立快照可显式选择CPU或互斥排队的CUDA。
    async_validation: bool = False
    validation_device: str = 'cpu'
    validation_cpu_threads: int = 4


@dataclass
class AnalysisConfig:
    """与旧 Mel/F0 独立的只读附加观测。深度模型的分数用于筛查，保持未校准属性。"""
    analyzer_model: str = 'checkpoints/analyzer/analyzer.onnx'
    analyzer_metadata: str = 'checkpoints/analyzer/analyzer_metadata.json'
    pitch_model: str = 'checkpoints/analyzer/pitch.onnx'
    pitch_metadata: str = 'checkpoints/analyzer/pitch_metadata.json'
    filename: str = 'analysis.data'
    minimum_rms_dbfs: float = -65.
    periodicity_threshold: float = .7


@dataclass
class Config:
    schema_version: int = 2
    task: str = 'unified'  # 仅存量模型使用 unified；独立新模型显式声明角色。
    analysis: AnalysisConfig = field(default_factory=AnalysisConfig)
    audio: dict[str, Any] = field(default_factory=lambda: {
        'sample_rate': 44100, 'hop_size': 512, 'n_fft': 2048, 'win_size': 2048,
        'num_mels': 128, 'fmin': 40, 'fmax': 16000})
    model: ModelConfig = field(default_factory=ModelConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    data: dict[str, Any] = field(default_factory=lambda: {
        'max_phrase_seconds': 12.0, 'min_phrase_seconds': .25, 'validation_fraction': .05,
        'channel_policy': 'reject', 'alignment_tolerance_seconds': .05,
        'missing_score': 'reject', 'pitch_device': 'cpu', 'rest_voicing_policy': 'mask'})
    dataset_config: str = 'configs/datasets.yaml'
    vocoder_checkpoint: str = 'checkpoints/pc_nsf_hifigan_44.1k_hop512_128bin_2025.02/model.ckpt'
    pitch_checkpoint: str = 'checkpoints/rmvpe/model.pt'

    def to_dict(self) -> dict[str, Any]:
        """保存完整生效值；不把继承路径、顶层别名或 YAML 语法带入 checkpoint。"""
        result = asdict(self)
        if self.model.speaker_base_revision == 0:
            # 未启用的新能力不能改变历史检查点的规范化字典与配置指纹。
            result['model'].pop('speaker_base_revision')
            if self.training.speaker_base_probability == self.training.speaker_interpolation_probability == 0.:
                result['training'].pop('speaker_base_probability')
                result['training'].pop('speaker_interpolation_probability')
        if self.training.lr_scheduler == 'warmup_cosine':
            # 历史配置没有这些键，不能因新增可选调度器改变其config_hash，
            # 更不能让已选完整PT在导出/严格恢复时被当成另一份训练配置。
            for name in ('lr_scheduler', 'lr_decay_steps', 'lr_decay_gamma',
                         'lr_slow_start_steps', 'lr_slow_start_reference_steps'):
                result['training'].pop(name)
        elif not self.training.lr_slow_start_steps:
            # 未启用的缓降段不改变已有纯StepLR断点的序列化合同。
            result['training'].pop('lr_slow_start_steps')
            result['training'].pop('lr_slow_start_reference_steps')
        return result


# 这是有意限制的公开顶层字段表；只映射本项目实际实现的配置，
# 不接受其它任务选择器或未实现字段。
TOP_LEVEL_FIELD_MAP: dict[str, tuple[str, ...]] = {
    'audio_sample_rate': ('audio', 'sample_rate'),
    'audio_num_mel_bins': ('audio', 'num_mels'),
    'hop_size': ('audio', 'hop_size'),
    'fft_size': ('audio', 'n_fft'),
    'win_size': ('audio', 'win_size'),
    'fmin': ('audio', 'fmin'),
    'fmax': ('audio', 'fmax'),
    'hidden_size': ('model', 'hidden_size'),
    'num_heads': ('model', 'num_heads'),
    'encoder_layers': ('model', 'encoder_layers'),
    'state_layers': ('model', 'state_layers'),
    'phonator_layers': ('model', 'phonator_layers'),
    'flow_layers': ('model', 'flow_layers'),
    'ffn_multiplier': ('model', 'ffn_multiplier'),
    'kernel_size': ('model', 'kernel_size'),
    'dropout': ('model', 'dropout'),
    'state_stride': ('model', 'state_stride'),
    'gradient_checkpointing': ('model', 'gradient_checkpointing'),
    'pitch_limit_cents': ('model', 'pitch_limit_cents'),
    'mel_mean': ('model', 'mel_mean'),
    'mel_std': ('model', 'mel_std'),
    'flow_steps': ('model', 'flow_steps'),
    'seed': ('training', 'seed'),
    'device': ('training', 'device'),
    'precision': ('training', 'precision'),
    'max_updates': ('training', 'max_steps'),
    'min_learning_rate': ('training', 'min_learning_rate'),
    'warmup_steps': ('training', 'warmup_steps'),
    'lr_scheduler': ('training', 'lr_scheduler'),
    'lr_decay_steps': ('training', 'lr_decay_steps'),
    'lr_decay_gamma': ('training', 'lr_decay_gamma'),
    'lr_slow_start_steps': ('training', 'lr_slow_start_steps'),
    'lr_slow_start_reference_steps': ('training', 'lr_slow_start_reference_steps'),
    'grad_clip': ('training', 'grad_clip'),
    'accumulate_grad_batches': ('training', 'accumulate_grad_batches'),
    'max_batch_frames': ('training', 'max_batch_frames'),
    'max_batch_size': ('training', 'max_batch_size'),
    'ds_workers': ('training', 'num_workers'),
    'val_check_interval': ('training', 'validate_every'),
    'save_every': ('training', 'save_every'),
    'log_every': ('training', 'log_every'),
    'num_ckpt_keep': ('training', 'keep_checkpoints'),
    'permanent_ckpt_start': ('training', 'permanent_ckpt_start'),
    'permanent_ckpt_interval': ('training', 'permanent_ckpt_interval'),
    'tensorboard': ('training', 'tensorboard'),
    'tensorboard_media_interval': ('training', 'tensorboard_media_interval'),
    'num_valid_plots': ('training', 'num_valid_plots'),
    'val_with_vocoder': ('training', 'val_with_vocoder'),
    'finetune_enabled': ('training', 'finetune_enabled'),
    'finetune_ckpt_path': ('training', 'finetune_ckpt_path'),
    'finetune_ignored_params': ('training', 'finetune_ignored_params'),
    'finetune_strict_shapes': ('training', 'finetune_strict_shapes'),
    'finetune_use_ema': ('training', 'finetune_use_ema'),
    'freezing_enabled': ('training', 'freezing_enabled'),
    'frozen_params': ('training', 'frozen_params'),
    'adaptive_resources': ('training', 'adaptive_resources'),
    'resource_interval': ('training', 'resource_interval'),
    'min_workers': ('training', 'min_workers'),
    'max_workers': ('training', 'max_workers'),
    'prefetch_factor': ('training', 'prefetch_factor'),
    'pin_memory': ('training', 'pin_memory'),
    'cpu_threads': ('training', 'cpu_threads'),
    'resource_memory_fraction': ('training', 'resource_memory_fraction'),
    'gpu_memory_reserve_mb': ('training', 'gpu_memory_reserve_mb'),
    'gpu_prefetch': ('training', 'gpu_prefetch'),
    'pl_trainer_devices': ('training', 'devices'),
    'distributed_backend': ('training', 'distributed_backend'),
    'ema_decay': ('training', 'ema_decay'),
    'output_dir': ('training', 'output_dir'),
    'binary_data_dir': ('training', 'prepared_dir'),
    'vocoder_ckpt': ('vocoder_checkpoint',),
    'pe_ckpt': ('pitch_checkpoint',),
}
OPTIMIZER_FIELD_MAP = {'lr': ('training', 'learning_rate'),
                       'weight_decay': ('training', 'weight_decay'),
                       'optimizer_cls': ('training', 'optimizer_cls'),
                       'muon_args': ('training', 'muon_args'),
                       'adamw_args': ('training', 'adamw_args')}
_SECTION_CLASSES = {'model': ModelConfig, 'loss': LossConfig,
                    'training': TrainingConfig, 'analysis': AnalysisConfig}
_SECTION_FIELDS = {name: {spec.name for spec in fields(cls)}
                   for name, cls in _SECTION_CLASSES.items()}
_SECTION_FIELDS.update(audio=set(Config().audio), data=set(Config().data))


def _mapping(value: Any, label: str) -> dict[str, Any]:
    """先校验容器和键类型，让错误 YAML 始终获得可定位的配置错误。"""
    if not isinstance(value, dict) or any(not isinstance(key, str) for key in value):
        raise ValueError(f'{label} 必须是字符串键的配置映射')
    return value


def _known_keys(values: dict[str, Any], allowed: set[str], label: str) -> None:
    unknown = set(values) - allowed
    if unknown:
        raise ValueError(f'{label} 存在未知配置项：{sorted(unknown)}')


def _validate_tree(value: Any, active: set[int] | None = None) -> None:
    """拒绝 YAML 自引用锚点；普通共享锚点允许，不能用其构造无限递归配置。"""
    if not isinstance(value, (dict, list)):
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
    """同一文件只允许一种写法；即使值相同也拒绝顶层/嵌套碰撞。"""
    destination = values if len(target) == 1 else values.setdefault(target[0], {})
    if target[-1] in destination:
        raise ValueError(f'配置碰撞：{source} 与 {".".join(target)} 重复指定同一项')
    destination[target[-1]] = deepcopy(item)


def _normalize_fields(values: Any) -> dict[str, Any]:
    """每个继承层独立规范化，再合并；不会让默认层的嵌套字段阻断显式覆盖。"""
    values = _mapping(values, '配置根节点')
    canonical = {spec.name for spec in fields(Config)}
    _known_keys(values, canonical | set(TOP_LEVEL_FIELD_MAP) | {'optimizer_args'}, 'Config')
    normalized = {}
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
    values = _mapping(values, cls.__name__)
    _known_keys(values, {spec.name for spec in fields(cls)}, cls.__name__)
    return cls(**values)


def _validate_scalar_types(value: Any) -> None:
    """bool 是 int 子类，必须排除；浮点字段允许整数数值但不能接受 NaN/Inf。"""
    for spec in fields(value):
        item = getattr(value, spec.name)
        expected = spec.type
        if expected in (int, 'int') and type(item) is not int:
            raise ValueError(f'{type(value).__name__}.{spec.name} 必须为整数')
        if expected in (bool, 'bool') and type(item) is not bool:
            raise ValueError(f'{type(value).__name__}.{spec.name} 必须为布尔值')
        if expected in (str, 'str') and not isinstance(item, str):
            raise ValueError(f'{type(value).__name__}.{spec.name} 必须为字符串')
        if expected in (float, 'float') and (type(item) not in (int, float) or not math.isfinite(item)):
            raise ValueError(f'{type(value).__name__}.{spec.name} 必须为有限数值')


def config_from_dict(values: dict[str, Any]) -> Config:
    """恢复生效配置，旧字典缺省的新字段由默认值补齐；不解释 base_config 文件指令。"""
    _validate_tree(values)
    values = _normalize_fields(values)
    for name, cls in _SECTION_CLASSES.items():
        if name in values:
            values[name] = _construct(cls, values[name])
    defaults = Config()
    for name in ('audio', 'data'):
        values[name] = {**getattr(defaults, name), **values.get(name, {})}
    config = _construct(Config, values)
    m, t = config.model, config.training
    for section in (config, m, t, config.loss, config.analysis):
        _validate_scalar_types(section)
    if config.schema_version != 2:
        raise ValueError('此入口只读取 Chaosinger v2 配置；不接受其它配置格式')
    if config.task not in ('unified', 'acoustic', 'variance'):
        raise ValueError('task 只允许 acoustic、variance 或存量 unified')
    if not 0. <= m.reflow_t0 < 1.:
        raise ValueError('model.reflow_t0 必须在 [0,1)')
    if not 0. < m.voicing_threshold < 1.:
        raise ValueError('model.voicing_threshold 必须在 (0,1)')
    if type(m.registration_control_revision) is not int or m.registration_control_revision != 2:
        raise ValueError('新正式程序仅允许model.registration_control_revision=2，旧模型请使用2.3.5')
    if m.source_filter_revision not in (0, 1, 2) or (m.source_filter_revision and config.task != 'acoustic'):
        raise ValueError('model.source_filter_revision 仅支持 0 或 Acoustic 的版本 1/2')
    if (type(m.acoustic_identity_revision) is not int or m.acoustic_identity_revision not in (0, 1, 2)
            or (m.acoustic_identity_revision and config.task != 'acoustic')):
        raise ValueError('model.acoustic_identity_revision仅支持0或Acoustic的版本1/2')
    if (type(m.speaker_base_revision) is not int or m.speaker_base_revision not in (0, 1, 2)
            or (m.speaker_base_revision and config.task not in ('variance', 'acoustic'))):
        raise ValueError('model.speaker_base_revision仅支持0或VAR/ACO的版本1/2')
    if m.speaker_base_revision and config.task == 'acoustic' and m.acoustic_identity_revision != 2:
        raise ValueError('共享中立底模的ACO必须使用完整身份版本2，保证各注入支路同源')
    if (not 0. <= t.speaker_base_probability <= 1.
            or not 0. <= t.speaker_interpolation_probability <= 1.
            or t.speaker_base_probability + t.speaker_interpolation_probability > 1.):
        raise ValueError('底模端点与中间身份采样概率须在[0,1]，合计不能超过1')
    if ((t.speaker_base_probability or t.speaker_interpolation_probability)
            and m.speaker_base_revision != 1):
        raise ValueError('身份强度采样只允许用于版本1共享中立底模；版本0/2的两项采样概率必须为0')
    if (type(m.variance_vibrato_revision) is not int or m.variance_vibrato_revision not in (0, 1)
            or (m.variance_vibrato_revision and config.task != 'variance')):
        raise ValueError('model.variance_vibrato_revision仅支持0或Variance的版本1')
    if (type(m.variance_vibrato_condition_revision) is not int
            or m.variance_vibrato_condition_revision not in (0, 1)
            or (m.variance_vibrato_condition_revision
                and (config.task != 'variance' or m.variance_vibrato_revision != 1))):
        raise ValueError('颤音条件隔离只支持显式新版VAR，旧配置默认0保持原行为')
    if (type(m.variance_carrier_branch_revision) is not int
            or m.variance_carrier_branch_revision not in (0, 1, 2, 3)
            or (m.variance_carrier_branch_revision and (config.task != 'variance'
                or m.variance_vibrato_revision != 1 or m.variance_vibrato_condition_revision != 1))):
        raise ValueError('独立载波分支只支持Variance的音符相位/条件隔离版本1、2或从零联合版本3')
    if t.teacher_hold_steps < 0 or t.teacher_decay_steps < 1 or not 0. <= t.teacher_min_ratio <= 1.:
        raise ValueError('教师强制步数与比例配置越界')
    if (type(t.teacher_sampling_revision) is not int or t.teacher_sampling_revision not in (0, 1, 2)
            or (t.teacher_sampling_revision and (config.task != 'acoustic'
                or config.loss.objective_version != 5))):
        raise ValueError('教师端点抽样只支持Acoustic v5的显式版本1/2，默认0保留旧路径')
    if (not 0. <= t.acoustic_identity_state_dropout <= 1.
            or (t.acoustic_identity_state_dropout > 0.
                and (config.task != 'acoustic' or m.acoustic_identity_revision not in (1, 2)))):
        raise ValueError('training.acoustic_identity_state_dropout须在[0,1]，非零仅支持Acoustic identity1/2')
    if (not 0. <= t.acoustic_identity_language_augmentation <= 1.
            or (t.acoustic_identity_language_augmentation > 0.
                and (config.task != 'acoustic' or m.acoustic_identity_revision != 2))):
        raise ValueError('training.acoustic_identity_language_augmentation须在[0,1]，非零仅支持Acoustic identity2')
    if not 0. <= t.acoustic_identity_timing_augmentation <= 1.:
        raise ValueError('training.acoustic_identity_timing_augmentation须在[0,1]')
    if t.acoustic_identity_timing_augmentation > 0.:
        if config.task != 'acoustic' or m.acoustic_identity_revision != 2:
            raise ValueError('时长形变候选仅支持Acoustic独立逐层身份版本2')
        if any(getattr(config.loss, field) != 0. for field in (
                'waveform', 'flow_velocity_terminal', 'flow_singing_texture', 'flow_singing_structure',
                'flow_endpoint_full', 'flow_endpoint_low')):
            raise ValueError('时长形变候选须关闭原波形及独立Flow端点辅助，避免混用不同时间轴目标')
    if t.acoustic_condition_mode not in ('online', 'cached', 'embedded'):
        raise ValueError('training.acoustic_condition_mode 只允许 online、cached 或 embedded')
    if (Path(t.acoustic_cache_filename).name != t.acoustic_cache_filename
            or Path(t.acoustic_cache_filename).suffix != '.data'
            or t.acoustic_cache_filename.casefold() in ('features.data', config.analysis.filename.casefold())
            or any(c in t.acoustic_cache_filename for c in '\\/:')):
        raise ValueError('training.acoustic_cache_filename 必须为独立的 .data 文件名')
    if min(t.waveform_batch_size, t.waveform_batch_frames, t.validation_cpu_threads) < 1:
        raise ValueError('波形分组预算和验证 CPU 线程必须大于零')
    if t.validation_device not in ('cpu', 'cuda', 'cuda:0'):
        raise ValueError('独立验证设备只允许 cpu、cuda 或 cuda:0；CUDA评估共用队列互斥锁')
    if t.flow_singing_endpoint_execution not in ('direct_trimmed', 'checkpointed'):
        raise ValueError('training.flow_singing_endpoint_execution只允许direct_trimmed或checkpointed')
    if config.loss.waveform_gradient_mode not in ('full', 'source_only'):
        raise ValueError('loss.waveform_gradient_mode 只允许 full 或 source_only')
    if type(t.waveform_samples) is not int or t.waveform_samples < 0:
        raise ValueError('training.waveform_samples必须为非负整数，不能使用bool')
    if t.waveform_samples > 0 and (config.task != 'acoustic'
                                  or config.loss.waveform_gradient_mode != 'source_only'):
        raise ValueError('波形辅助抽样仅支持Acoustic的source_only梯度模式')
    if t.variance_checkpoint is not None:
        if config.task != 'acoustic' or not isinstance(t.variance_checkpoint, str):
            raise ValueError('variance_checkpoint 仅为 Acoustic 的项目相对冻结检查点路径')
        project_path(t.variance_checkpoint, output=True)
    analysis = config.analysis
    for path in (analysis.analyzer_model, analysis.analyzer_metadata, analysis.pitch_model, analysis.pitch_metadata):
        project_path(path, output=True)
    if (Path(analysis.filename).name != analysis.filename or Path(analysis.filename).suffix != '.data'
            or analysis.filename.casefold() == 'features.data' or any(c in analysis.filename for c in '\\/:')):
        raise ValueError('analysis.filename 必须为独立的 .data 文件名，不得使用 features.data')
    if not -120. <= analysis.minimum_rms_dbfs <= 0. or not .5 < analysis.periodicity_threshold <= 1.:
        raise ValueError('附加分析的 RMS 或周期性阈值越界，周期性阈值必须大于 0.5')
    if m.hidden_size < 16 or m.num_heads < 1 or m.hidden_size % (2 * m.num_heads):
        raise ValueError('hidden_size 必须能被 2*num_heads 整除，以保持完整的旋转注意力')
    if any(v < 1 for v in (m.encoder_layers, m.state_layers, m.phonator_layers,
                           m.flow_layers, m.state_stride, m.flow_steps, m.ffn_multiplier)):
        raise ValueError('模型层数、stride、flow 步数必须为正整数')
    if (m.kernel_size < 3 or m.kernel_size % 2 == 0 or not 0 <= m.dropout < 1
            or m.mel_std <= 0 or m.pitch_limit_cents <= 0):
        raise ValueError('模型的卷积核、dropout、mel 尺度或音高边界无效')
    if t.precision not in ('fp32', 'bf16', 'fp16') or t.device not in ('cpu', 'cuda', 'auto'):
        raise ValueError('precision 只允许 fp32/bf16/fp16，device 只允许 cpu/cuda/auto')
    if min(t.max_steps, t.accumulate_grad_batches, t.max_batch_frames, t.max_batch_size,
           t.validate_every, t.save_every, t.log_every, t.keep_checkpoints) <= 0:
        raise ValueError('训练步数、batch、间隔与保留数量必须大于零')
    if not 0 <= t.seed < 2**63 or not 0 <= t.warmup_steps < t.max_steps:
        raise ValueError('seed 必须位于 [0, 2**63)，warmup_steps 必须位于 [0, max_steps)')
    if (t.num_workers < 0 or t.learning_rate <= 0
            or not 0 <= t.min_learning_rate <= t.learning_rate or not 0 <= t.ema_decay < 1):
        raise ValueError('优化器或 EMA 配置无效')
    if t.lr_scheduler not in ('warmup_cosine', 'warmup_step'):
        raise ValueError('lr_scheduler只支持旧warmup_cosine或固定时钟warmup_step')
    if t.lr_decay_steps < 1 or not 0 < t.lr_decay_gamma < 1:
        raise ValueError('lr_decay_steps必须为正整数，lr_decay_gamma必须位于(0,1)')
    if t.lr_scheduler == 'warmup_step' and t.min_learning_rate != 0:
        raise ValueError('warmup_step不使用固定LR下限，请将min_learning_rate显式设为0')
    if t.lr_slow_start_steps < 0 or t.lr_slow_start_reference_steps < 1:
        raise ValueError('LR缓降分界不能为负，固定参考周期必须为正整数')
    if (t.lr_scheduler == 'warmup_step' and t.lr_slow_start_steps
            and not t.warmup_steps < t.lr_slow_start_steps < t.lr_slow_start_reference_steps):
        raise ValueError('LR缓降分界必须位于warmup与固定参考周期之间')
    if t.grad_clip <= 0 or t.weight_decay < 0:
        raise ValueError('梯度边界或权重衰减无效')
    if t.optimizer_cls not in ('modules.optimizer.muon.Muon_AdamW', 'torch.optim.AdamW'):
        raise ValueError('optimizer_cls 只支持项目自定义 Muon_AdamW 或显式旧版 AdamW；不使用 torch.optim.Muon')
    for label, args, allowed in (
            ('muon_args', t.muon_args, {'weight_decay', 'momentum', 'nesterov', 'ns_steps'}),
            ('adamw_args', t.adamw_args, {'weight_decay', 'betas', 'eps', 'amsgrad'})):
        _mapping(args, label)
        _known_keys(args, allowed, label)
        for name, val in args.items():
            if name in ('nesterov', 'amsgrad'):
                if type(val) is not bool:
                    raise ValueError(f'{label}.{name} 必须为布尔值')
            elif name == 'ns_steps':
                if type(val) is not int or not 1 <= val <= 20:
                    raise ValueError('muon_args.ns_steps 必须为 1..20 的整数')
            elif name == 'betas':
                if (not isinstance(val, (tuple, list)) or len(val) != 2
                        or any(type(x) not in (int, float) or not 0 <= x < 1 for x in val)):
                    raise ValueError('adamw_args.betas 必须是两个 [0,1) 数值')
            elif (type(val) not in (int, float) or not math.isfinite(val) or val < 0
                  or (name == 'momentum' and val >= 1) or (name == 'eps' and val <= 0)):
                raise ValueError(f'{label}.{name} 无效')
    if (min(t.permanent_ckpt_start, t.permanent_ckpt_interval, t.num_valid_plots,
            t.min_workers, t.cpu_threads, t.gpu_memory_reserve_mb) < 0
            or min(t.tensorboard_media_interval, t.resource_interval, t.prefetch_factor) <= 0
            or t.max_workers < t.min_workers or t.max_workers > 64
            or not 0 < t.resource_memory_fraction < 1):
        raise ValueError('检查点/监控/自适应资源的边界或间隔无效')
    if (t.devices != 'auto' and (type(t.devices) is not int or t.devices < 1)):
        raise ValueError('pl_trainer_devices 只支持 auto 或正整数进程数')
    if t.distributed_backend not in ('auto', 'gloo', 'nccl'):
        raise ValueError('distributed_backend 只支持 auto/gloo/nccl')
    for name in ('frozen_params', 'finetune_ignored_params'):
        values_list = getattr(t, name)
        if (not isinstance(values_list, list) or any(not isinstance(x, str) or not x.strip() for x in values_list)
                or len(values_list) != len(set(values_list))):
            raise ValueError(f'{name} 必须为不重复的非空参数前缀/模式列表')
    if t.finetune_enabled:
        if not isinstance(t.finetune_ckpt_path, str) or not t.finetune_ckpt_path.strip():
            raise ValueError('finetune_enabled 需要 finetune_ckpt_path')
        project_path(t.finetune_ckpt_path, output=True)
    elif t.finetune_ckpt_path is not None and not isinstance(t.finetune_ckpt_path, str):
        raise ValueError('finetune_ckpt_path 必须为相对路径字符串或 null')
    for key, val in asdict(config.loss).items():
        if key in ('waveform_gradient_mode', 'low_energy_logmel_threshold',
                   'flow_endpoint_low_logmel_threshold', 'flow_velocity_terminal_logmel_threshold'):
            # 枚举已在前面单独验证，不能按数值损失权重比较。
            continue
        if val < 0:
            raise ValueError(f'loss.{key} 必须是有限非负数')
    objective_versions = {'unified': (3,), 'variance': (4,), 'acoustic': (4, 5)}[config.task]
    if config.loss.objective_version not in objective_versions:
        raise ValueError(f'{config.task} 的 objective_version 必须属于 {objective_versions}，且匹配独立训练状态')
    if (type(config.loss.variance_spread_revision) is not int
            or config.loss.variance_spread_revision not in (0, 1)):
        raise ValueError('loss.variance_spread_revision 只支持0（旧方差）或1（同向协方差）')
    if config.loss.variance_spread_revision != 0 and config.task != 'variance':
        raise ValueError('同向代理展开目标只用于Variance')
    if (type(config.loss.variance_pitch_revision) is not int
            or config.loss.variance_pitch_revision not in (0, 1)):
        raise ValueError('loss.variance_pitch_revision 只支持0或1')
    if config.loss.variance_pitch_beta <= 0.:
        raise ValueError('loss.variance_pitch_beta必须为正数')
    if (config.loss.variance_pitch_revision or config.loss.variance_pitch_delta > 0.
            or config.loss.variance_duration_ratio > 0.) and config.task != 'variance':
        raise ValueError('音高轮廓与音符内比例目标只用于Variance')
    if config.loss.variance_pitch_delta > 0. and config.loss.variance_pitch_revision == 0:
        raise ValueError('音高轮廓监督需要显式选择新版音高目标')
    vibrato_weights = (config.loss.variance_vibrato_residual, config.loss.variance_vibrato_extent,
                       config.loss.variance_vibrato_rate, config.loss.variance_vibrato_rate_health)
    if (type(config.loss.variance_vibrato_target_revision) is not int
            or config.loss.variance_vibrato_target_revision not in (0, 1, 2)):
        raise ValueError('loss.variance_vibrato_target_revision只支持0、1或2')
    if (type(config.loss.variance_vibrato_balance_revision) is not int
            or config.loss.variance_vibrato_balance_revision not in (0, 1, 2)):
        raise ValueError('loss.variance_vibrato_balance_revision只支持0、1或2')
    if config.loss.variance_vibrato_balance_revision and (config.task != 'variance'
            or m.variance_vibrato_revision != 1 or config.loss.variance_vibrato_target_revision not in (1, 2)):
        raise ValueError('分类质量归一必须绑定新版VAR时钟和无死区目标')
    if (isinstance(config.loss.variance_vibrato_parameter_beta, bool)
            or not isinstance(config.loss.variance_vibrato_parameter_beta, (int, float))
            or not math.isfinite(config.loss.variance_vibrato_parameter_beta)
            or config.loss.variance_vibrato_parameter_beta <= 0.):
        raise ValueError('loss.variance_vibrato_parameter_beta必须为有限正数')
    if config.loss.variance_vibrato_target_revision and (config.task != 'variance'
            or m.variance_vibrato_revision != 1):
        raise ValueError('无死区颤音目标必须绑定新版VAR时钟')
    if any(vibrato_weights) and (config.task != 'variance' or m.variance_vibrato_revision != 1
                                or config.loss.variance_pitch_revision != 1):
        raise ValueError('相位无关颤音目标要求显式新版VAR时钟和新版音高目标')
    if config.loss.variance_state_anchor > 0. and config.task != 'variance':
        raise ValueError('冻结VAR状态锚只用于Variance，不能替代声学条件')
    if t.variance_state_anchor_path is not None:
        if not isinstance(t.variance_state_anchor_path, str) or not t.variance_state_anchor_path.strip():
            raise ValueError('variance_state_anchor_path必须为项目相对路径或null')
        project_path(t.variance_state_anchor_path, output=True)
    if config.loss.variance_state_anchor > 0. and t.variance_state_anchor_path is None:
        raise ValueError('状态锚损失必须绑定已离线核验的原父状态缓存')
    if config.loss.articulation_direction > 0. and config.task != 'variance':
        raise ValueError('articulation_direction 只用于 Variance 的声乐状态训练')
    if not 0. < config.loss.clear_voice_loss_share < 1.:
        raise ValueError('loss.clear_voice_loss_share 必须在 (0,1)')
    if config.loss.flow_backbone_grad > 1:
        raise ValueError('loss.flow_backbone_grad 必须在 [0, 1]')
    if config.loss.reflow_bridge_revision not in (1, 2):
        raise ValueError('loss.reflow_bridge_revision 只支持1（历史桥）或2（部署一致桥）')
    if config.loss.reflow_bridge_revision != 1 and config.task != 'acoustic':
        raise ValueError('部署一致Reflow训练桥只用于Acoustic')
    if config.loss.low_energy_mel > 0. and config.task != 'acoustic':
        raise ValueError('低能Mel补充只用于Acoustic')
    if config.loss.low_energy_logmel_threshold >= 0.:
        raise ValueError('loss.low_energy_logmel_threshold 必须为负的自然对数Mel阈值')
    if config.loss.flow_endpoint_low_logmel_threshold >= 0.:
        raise ValueError('loss.flow_endpoint_low_logmel_threshold 必须为负自然对数Mel阈值')
    if config.loss.flow_endpoint_chunk_size < 1:
        raise ValueError('loss.flow_endpoint_chunk_size 必须为正整数')
    if config.loss.flow_endpoint_full > 0. or config.loss.flow_endpoint_low > 0.:
        if config.task != 'acoustic' or m.flow_steps != 8:
            raise ValueError('Flow终点监督只支持Acoustic实际部署的8步Heun')
    if config.loss.flow_velocity_terminal_logmel_threshold >= 0.:
        raise ValueError('loss.flow_velocity_terminal_logmel_threshold必须为负自然对数Mel阈值')
    if config.loss.flow_velocity_terminal_revision not in (1, 2):
        raise ValueError('loss.flow_velocity_terminal_revision只支持1（训练velocity）或2（部署起点一阶代理）')
    if config.loss.flow_velocity_terminal > 0.:
        if config.task != 'acoustic' or config.loss.flow <= 0.:
            raise ValueError('flow_velocity_terminal仅用于已有正权重Flow的Acoustic训练')
        if config.loss.waveform_gradient_mode != 'source_only':
            raise ValueError('flow_velocity_terminal候选必须保留现行source_only波形梯度边界')
        if config.loss.flow_endpoint_full > 0. or config.loss.flow_endpoint_low > 0.:
            raise ValueError('线性velocity终点代理不能与旧Heun终点热叠加，需主线显式目标迁移')
    if config.loss.singing_texture > 0. or config.loss.flow_singing_texture > 0.:
        if config.task != 'acoustic' or config.loss.waveform_gradient_mode != 'source_only':
            raise ValueError('演唱纹理辅助仅用于Acoustic/source_only')
        if not 0. <= config.loss.singing_texture_frequency_hz < config.audio['fmax']:
            raise ValueError('演唱高频下界必须落在原音频通带内')
        window = config.loss.singing_texture_window_frames
        if type(window) is not int or window < 3 or window % 2 != 1:
            raise ValueError('演唱纹理统计窗必须为至少3帧的奇数')
    if config.loss.flow_singing_texture > 0.:
        if (config.loss.flow_velocity_terminal <= 0. or config.loss.flow_velocity_terminal_revision != 2
                or config.loss.flow <= 0.):
            raise ValueError('Flow演唱纹理必须复用已开启的revision2一次部署起点预测')
    for name in ('singing_structure', 'flow_singing_structure'):
        value = getattr(config.loss, name)
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0.:
            raise ValueError(f'loss.{name}必须为有限非负数')
    for name in ('singing_structure_start_step', 'singing_structure_warmup_steps'):
        value = getattr(config.loss, name)
        if type(value) is not int or value < 0:
            raise ValueError(f'loss.{name}必须为非负整数')
    if config.loss.singing_structure > 0. or config.loss.flow_singing_structure > 0.:
        if config.task != 'acoustic' or config.loss.waveform_gradient_mode != 'source_only':
            raise ValueError('演唱结构补充仅用于Acoustic/source_only，不能改变波形梯度边界')
    if config.loss.flow_singing_structure > 0.:
        if (config.loss.flow_velocity_terminal <= 0. or config.loss.flow_velocity_terminal_revision != 2
                or config.loss.flow <= 0.):
            raise ValueError('Flow演唱结构必须复用已开启的revision2一次部署起点预测')
    for name in ('flow_singing_endpoint_samples', 'flow_singing_endpoint_start_step',
                 'flow_singing_endpoint_warmup_steps'):
        value = getattr(config.loss, name)
        if type(value) is not int or value < 0:
            raise ValueError(f'loss.{name}必须为非负整数')
    if config.loss.flow_singing_endpoint_samples:
        if (config.task != 'acoustic' or config.loss.waveform_gradient_mode != 'source_only'
                or config.loss.flow <= 0. or config.loss.flow_velocity_terminal <= 0.
                or config.loss.flow_velocity_terminal_revision != 2 or m.flow_steps != 8
                or config.loss.flow_singing_texture + config.loss.flow_singing_structure <= 0.):
            raise ValueError('终点纹理候选必须保留Acoustic/source_only、revision2及实际8步Flow正权重')
    if any(type(v) not in (int, float) or not math.isfinite(v) for v in config.audio.values()):
        raise ValueError('audio 只允许有限数值')
    dimensions = ('sample_rate', 'hop_size', 'n_fft', 'win_size', 'num_mels')
    if any(type(config.audio[key]) is not int for key in dimensions):
        raise ValueError('采样率、hop、FFT、窗长与 mel 数必须为整数')
    if min(config.audio[key] for key in dimensions) <= 0:
        raise ValueError('音频尺寸必须为正')
    if max(config.audio['hop_size'], config.audio['win_size']) > config.audio['n_fft']:
        raise ValueError('audio.hop_size 和 audio.win_size 不得大于 audio.n_fft')
    if not 0 <= config.audio['fmin'] < config.audio['fmax'] <= config.audio['sample_rate'] / 2:
        raise ValueError('mel 频率边界无效')
    for key in ('min_phrase_seconds', 'max_phrase_seconds', 'validation_fraction', 'alignment_tolerance_seconds'):
        if type(config.data[key]) not in (int, float) or not math.isfinite(config.data[key]):
            raise ValueError(f'data.{key} 必须为有限数值')
    if (not 0 < config.data['min_phrase_seconds'] < config.data['max_phrase_seconds']
            or not 0 < config.data['validation_fraction'] < 1):
        raise ValueError('乐句长度或验证集比例无效')
    if config.data['channel_policy'] not in ('reject', 'mean') or config.data['missing_score'] != 'reject':
        raise ValueError('声道策略只支持 reject/mean；数据层只支持 missing_score: reject')
    if config.data['alignment_tolerance_seconds'] < 0 or config.data['pitch_device'] not in ('cpu', 'cuda', 'auto'):
        raise ValueError('对齐容差或音高观察设备无效')
    if config.data['rest_voicing_policy'] not in ('mask', 'reject'):
        raise ValueError('休止/有声冲突策略只能为 mask 或 reject')
    project_path(config.dataset_config, output=True)
    for value in (config.vocoder_checkpoint, config.pitch_checkpoint):
        project_path(value)
    for value in (t.output_dir, t.prepared_dir):
        if project_path(value, output=True) == PROJECT_ROOT:
            raise ValueError('训练和数据输出目录不能是项目根目录')
    return config


class _UniqueKeyLoader(yaml.SafeLoader):
    """普通 SafeLoader 会覆盖重复键；主配置改为逐节点拒绝任何重复声明。"""

    def construct_mapping(self, node, deep=False):
        if not isinstance(node, yaml.MappingNode):
            raise ValueError('YAML 配置必须使用映射节点')
        result = {}
        for key_node, value_node in node.value:
            # 不让 YAML << 合并产生第二套覆盖规则；跨文件复用统一使用 base_config。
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
    """映射逐层合并，标量和列表整体替换；返回独立副本，避免共享 YAML 锚点被修改。"""
    merged = deepcopy(base)
    for name, item in override.items():
        if name in merged and isinstance(merged[name], dict) and isinstance(item, dict):
            merged[name] = _deep_merge(merged[name], item)
        else:
            merged[name] = deepcopy(item)
    return merged


def load_config(path: str | Path = 'configs/base.yaml') -> Config:
    """按 base_config 列表从左到右继承，最后应用当前文件；所有路径相对项目根。

    每个文件先查重复键、循环引用、未知字段与写法碰撞，防止错误被子层覆盖掩盖。
    只有最终生效的数值需要满足完整运行约束；父层可以只提供部分默认字段。
    """
    cache: dict[Path, dict[str, Any]] = {}
    active: list[Path] = []

    def read(relative: str | Path) -> dict[str, Any]:
        resolved = project_path(relative, output=True)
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
                raise ValueError('base_config 必须是非空相对路径字符串组成的列表（可为空列表）')
            normalized = _normalize_fields(raw)
            merged: dict[str, Any] = {}
            seen: set[Path] = set()
            for parent in parents:
                canonical_path = project_path(parent, output=True)
                if canonical_path in seen:
                    raise ValueError(f'base_config 列表重复引用：{parent}')
                seen.add(canonical_path)
                merged = _deep_merge(merged, read(parent))
            merged = _deep_merge(merged, normalized)
            cache[resolved] = merged
            return deepcopy(merged)
        except (ValueError, yaml.YAMLError) as error:
            raise ValueError(f'{display}：{error}') from error
        finally:
            active.pop()

    return config_from_dict(read(path))


def config_fingerprint(config: Config) -> str:
    """沿用原 SHA256 编码方式；完整生效值参与指纹，继承语法与顶层写法不参与。"""
    import hashlib
    return hashlib.sha256(json.dumps(config.to_dict(), sort_keys=True, ensure_ascii=False,
                                     allow_nan=False).encode('utf-8')).hexdigest()
