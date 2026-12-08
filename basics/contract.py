"""v3 唯一物理状态和序列化契约；禁止用形状猜测旧状态的语义。

状态采用固定顺序的逐轴线性编码，连续物理量从声明范围映射到 [-1, 1]。
清浊、概率和起音权重同样显式编码；padding 统一为编码零并由独立 mask
排除。零初始化和数值范围只是工程先验，绝不被当成分析器的训练真值。
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass
import hashlib
import json

import torch
from torch import nn

SCHEMA_VERSION = 3
CONTRACT_REVISION = 3
CONTRACT_BUFFER = '_chaosinger_contract_revision'
ONNX_INTERFACE = 'chaosinger.v3.onnx.v1'
ONSET_NAMES = ('balanced', 'breathy', 'glottal')
DYNAMICS_NAMES = ('dyn_log_rms', 'dyn_velocity', 'dyn_sf_ring')
ORAL_NAMES = ('jaw_lip_aperture', 'tongue_constriction_glide',
              'pharyngeal_resonance_expansion', 'glottal_air_polarity')
HF_HARMONIC_NAMES = tuple(f'hf_harmonic_db_{i}' for i in range(4))
HF_APERIODIC_NAMES = tuple(f'hf_aperiodic_db_{i}' for i in range(4))


@dataclass(frozen=True)
class StateField:
    """物理单位用于缓存/前端，范围仅用于网络有界编码。"""
    name: str
    lower: float
    upper: float
    neutral: float
    unit: str


STATE_FIELDS = (
    StateField('f0', 0., 4000., 0., 'Hz'),
    StateField('base_cents', -1200., 1200., 0., 'cents'),
    StateField('transition_cents', -2400., 2400., 0., 'cents'),
    StateField('vibrato_cents', -200., 200., 0., 'cents'),
    StateField('voiced', 0., 1., 0., 'bool'),
    StateField('voicing_probability', 0., 1., .5, 'probability'),
    StateField('local_probability_mass', 0., 1., .5, 'probability'),
    StateField('vibrato_rate_hz', 0., 12., 5.5, 'Hz'),
    StateField('vibrato_extent_cents', 0., 200., 5., 'cents'),
    StateField('egg_contact_quotient', 0., 1., .5, 'fraction'),
    *(StateField(name, -120., 20., -60., 'dB') for name in HF_HARMONIC_NAMES + HF_APERIODIC_NAMES),
    StateField('onset_glide_cents', -2400., 2400., 0., 'cents'),
    StateField('onset_attack_slope', -100., 100., 0., 'log_rms/s'),
    StateField('onset_glottal_stiffness', 0., 1., .5, 'relative'),
    StateField('onset_breathy_ratio', 0., 1., .5, 'fraction'),
    *(StateField('onset_' + name, 0., 1., 1. / 3., 'probability') for name in ONSET_NAMES),
    StateField('dyn_log_rms', -14., 2., -5., 'log_rms'),
    StateField('dyn_velocity', -100., 100., 0., 'log_rms/s'),
    StateField('dyn_sf_ring', -80., 40., -20., 'dB'),
    *(StateField(name, -1., 1., 0., 'projection') for name in ORAL_NAMES),
)
STATE_NAMES = tuple(field.name for field in STATE_FIELDS)
STATE_DIM = len(STATE_FIELDS)
STATE_INDEX = {name: i for i, name in enumerate(STATE_NAMES)}
STATE_SLICES = {
    'pitch': slice(0, 4), 'voicing': slice(4, 7), 'vibrato': slice(7, 9),
    'egg': slice(9, 10), 'hf_harmonic': slice(10, 14),
    'hf_aperiodic': slice(14, 18), 'onset': slice(18, 25),
    'dynamics': slice(25, 28), 'oral_projection': slice(28, 32),
}


def contract() -> dict:
    """缓存和部署必须保存完整顺序；仅保存 revision 不足以交换逐轴状态。"""
    return {'schema_version': SCHEMA_VERSION, 'revision': CONTRACT_REVISION,
            'interface': ONNX_INTERFACE, 'state_dim': STATE_DIM,
            'encoding': 'linear_minus_one_to_one_v3',
            'fields': [asdict(field) for field in STATE_FIELDS],
            'padding': 'encoded_zero_with_separate_bool_frame_mask',
            'analyzer_observation_dimensions': 119, 'analyzer_supervised_dimensions': 117}


def contract_hash() -> str:
    payload = json.dumps(contract(), ensure_ascii=False, sort_keys=True, separators=(',', ':'))
    return hashlib.sha256(payload.encode('utf-8')).hexdigest()


def require_contract(value: Mapping) -> None:
    """状态缓存必须逐字段匹配，拒绝缺失声明、旧 19 维及换标签迁移。"""
    # Python相等比较会把3.0当成3、False当成0；序列化身份必须比较规范JSON。
    # 禁止NaN/Infinity和不能写入JSON的对象，避免读取器与缓存SHA各自判定不同。
    if not isinstance(value, Mapping):
        raise ValueError('v3物理状态契约必须为完整元数据字典')
    try:
        observed = json.dumps(dict(value), ensure_ascii=False, sort_keys=True,
                              separators=(',', ':'), allow_nan=False)
        expected = json.dumps(contract(), ensure_ascii=False, sort_keys=True,
                              separators=(',', ':'), allow_nan=False)
    except (TypeError, ValueError) as error:
        raise ValueError('v3物理状态元数据必须为有限、可序列化的规范JSON') from error
    if observed != expected:
        raise ValueError('v3 物理状态契约不匹配；需要整数revision=3及完整32维字段声明')


def neutral_state_values() -> list[float]:
    """仅用于初始化/交互默认值，不可用来替代无标签的训练监督。"""
    return [2. * (field.neutral - field.lower) / (field.upper - field.lower) - 1.
            for field in STATE_FIELDS]


def _validate_frame_mask(mask: torch.Tensor | None, shape, device) -> None:
    """仅验证静态元数据，不在GPU逐轴同步；绝不允许跨样本或时间广播。"""
    if mask is not None and (not isinstance(mask, torch.Tensor) or mask.dtype != torch.bool
            or mask.ndim != 2 or mask.shape != shape or mask.device != device):
        raise ValueError('状态mask必须是同设备、严格同形的bool[B,T]，禁止广播')


def encode_state(values: Mapping[str, torch.Tensor], mask: torch.Tensor | None = None) -> torch.Tensor:
    """具名浮点[B,T]编码为完整32维状态；voiced单独允许bool物理输入。

    所有轴都须显式给出且同形、同设备，避免广播把一个样本的观测复制到整批。
    未知的额外轴同样拒绝，禁止夹带旧字段；padding只在最终输出位置清零。
    """
    if not isinstance(values, Mapping):
        raise ValueError('v3状态物理值必须为具名Tensor字典')
    missing, unknown = set(STATE_NAMES) - values.keys(), values.keys() - set(STATE_NAMES)
    if missing or unknown:
        raise ValueError(f'v3状态字段不完整或含未知轴：缺少{sorted(missing)}，未知{sorted(unknown)}')
    reference = values[STATE_NAMES[0]]
    if not isinstance(reference, torch.Tensor) or reference.ndim != 2:
        raise ValueError('每个物理状态轴必须为[B,T]Tensor')
    _validate_frame_mask(mask, reference.shape, reference.device)
    for field in STATE_FIELDS:
        value = values[field.name]
        if (not isinstance(value, torch.Tensor) or value.shape != reference.shape
                or value.device != reference.device or (not value.is_floating_point()
                and not (field.name == 'voiced' and value.dtype == torch.bool))):
            raise ValueError(f'{field.name}必须为同形、同设备浮点[B,T]；仅voiced可为bool')
    result = torch.stack([2. * (values[field.name].float() - field.lower)
                          / (field.upper - field.lower) - 1. for field in STATE_FIELDS], -1)
    # 0*NaN仍是NaN，不能用乘法清理不参与计算的padding；有效区的NaN不被伪填。
    return result if mask is None else torch.where(mask.unsqueeze(-1), result, 0.)


def decode_state(state: torch.Tensor, mask: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
    """只解码浮点[B,T,32]；不clamp有效值，保留训练梯度及显式无效标签。"""
    if (not isinstance(state, torch.Tensor) or not state.is_floating_point()
            or state.ndim != 3 or state.shape[-1] != STATE_DIM):
        raise ValueError('v3需要浮点[B,T,32]物理状态，拒绝整数或旧19维状态')
    _validate_frame_mask(mask, state.shape[:2], state.device)
    result = {field.name: (state[..., index].float() + 1.) * (.5 * (field.upper - field.lower))
              + field.lower for index, field in enumerate(STATE_FIELDS)}
    if mask is not None:
        result = {name: torch.where(mask, value, 0.) for name, value in result.items()}
    return result


def validate_state(state: torch.Tensor, mask: torch.Tensor) -> None:
    """边界入口只接受完整状态和显式布尔时轴，绝不依靠广播修复数据。"""
    if (not isinstance(state, torch.Tensor) or not state.is_floating_point()
            or state.ndim != 3 or state.shape[-1] != STATE_DIM or mask is None):
        raise ValueError('v3 state必须为浮点[B,T,32]并给出bool[B,T]时轴')
    _validate_frame_mask(mask, state.shape[:2], state.device)
    if not torch.onnx.is_in_onnx_export() and not torch.compiler.is_compiling():
        invalid = (~torch.isfinite(state) | (state.abs() > 1.00001)).any()
        if invalid:
            raise ValueError('v3编码状态必须有限且在[-1,1]内；旧19维不允许混载')


def _verify_state_dict(module, state_dict, prefix, local_metadata, strict,
                       missing_keys, unexpected_keys, error_msgs):
    """预加载钩子在写任何权重前执行；strict=False 同样不得绕过版本门禁。"""
    marker = state_dict.get(prefix + CONTRACT_BUFFER)
    if (not isinstance(marker, torch.Tensor) or marker.dtype != torch.int64
            or marker.ndim != 0 or marker.device.type == 'meta'
            or int(marker.detach().cpu()) != CONTRACT_REVISION):
        raise RuntimeError('拒绝非v3权重：持久化_chaosinger_contract_revision必须为int64标量3')
    forbidden = ('legacy_prior.', 'registration.', '_registration_contract_revision')
    if any(any(token in name[len(prefix):] for token in forbidden)
           for name in state_dict if name.startswith(prefix)):
        raise RuntimeError('拒绝旧模型混载：v3物理模型不接收旧状态分支权重')


def attach_contract(module: nn.Module) -> None:
    """所有公开 VAR/ACO 根模块保存相同的持久 revision，并严格执行加载门禁。"""
    module.register_buffer(CONTRACT_BUFFER, torch.tensor(CONTRACT_REVISION, dtype=torch.int64), persistent=True)
    module.register_load_state_dict_pre_hook(_verify_state_dict)
